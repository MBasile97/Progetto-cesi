import io
import json
import os
import re
import uuid
import wave
from typing import List, Dict, Any, Tuple

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import Response
import uvicorn
import edge_tts

from llama_cpp import Llama
from faster_whisper import WhisperModel

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver

# Importiamo lo stato e i tool
from world import (
    ispeziona_dispensa,
    guarda_calderone,
    regola_fuoco,
    aggiungi_ingrediente,
    mescola_calderone,
    verifica_pozione_completata,
    memorizza_informazione,
    cancella_informazione,         
    ottieni_memoria_formattata     
)

# ==========================================
# ⚙️ CONFIGURAZIONE PARAMETRI
# ==========================================
TEMPO_INATTIVITA_SECONDI = 20
VOICE_NAME = "it-IT-DiegoNeural"  # Voce neurale italiana (maschile naturale)
VOCABOLARIO_ALCHEMICO = (
    "Laboratorio alchemico, calderone, fuoco spento, basso, medio, alto, "
    "lacrima di fenice, polvere di stelle, radice di mandragora, zanna di serpente, "
    "dispensa, pozione della visione astrale, mescolare, alchimista, ricetta."
)

# ==========================================
# 1. SETUP MODELLI (STT, LLM)
# ==========================================
print("⏳ Inizializzazione Whisper (STT 'small') su CPU...")
# Modello 'small': circa 244M parametri, altissima precisione in italiano
whisper_stt = WhisperModel("small", device="cpu", compute_type="int8")
print("✅ Whisper 'small' pronto!")

print("⏳ Caricamento di Qwen 3.8 27B sulla RTX A4000...")
llm = Llama(
    model_path="./Qwen3.8-27B-UD-IQ4_XS.gguf",
    n_gpu_layers=-1,
    n_ctx=2048,
    verbose=False
)
print("✅ Qwen pronto!")

# ==========================================
# 2. SETUP TOOL E LANGGRAPH
# ==========================================
tools = [
    ispeziona_dispensa,
    guarda_calderone,
    regola_fuoco,
    aggiungi_ingrediente,
    mescola_calderone,
    verifica_pozione_completata,
    memorizza_informazione,
    cancella_informazione 
]
tools_schema = [convert_to_openai_tool(t) for t in tools]

BASE_SYSTEM_PROMPT = """Sei un alchimista esperto e collaborativo, compagno di laboratorio dell'utente.
Lavorate INSIEME per preparare pozioni alchemiche.
TU gestisci operativamente la dispensa, il calderone e il tuo taccuino di memoria a lungo termine usando i tuoi tool.
IMPORTANTE: TU NON CONOSCI LA RICETTA DELLA POZIONE! Solo il tuo compagno umano ha il ricettario.
Quando il compagno ti dà indicazioni vocali o ti chiede di ricordare qualcosa, esegui i tool necessari.
Rispondi SEMPRE in italiano cordiale, collaborativo e sintetico (è una conversazione a voce)."""

def parse_qwen_parameters(args_raw: str) -> Dict[str, Any]:
    args_raw = args_raw.strip()
    if not args_raw:
        return {}
    try:
        parsed = json.loads(args_raw)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    param_matches = re.findall(r"<parameter=([a-zA-Z0-9_]+)>\s*(.*?)\s*</parameter>", args_raw, re.DOTALL)
    if param_matches:
        result = {}
        for param_name, param_val in param_matches:
            val_clean = param_val.strip()
            try:
                result[param_name] = json.loads(val_clean)
            except Exception:
                result[param_name] = val_clean
        return result
    return {}

def call_model(state: MessagesState):
    all_messages = state["messages"]
    recent_messages = all_messages[-6:] if len(all_messages) > 6 else all_messages

    memoria_testo = ottieni_memoria_formattata()
    system_prompt_dinamico = BASE_SYSTEM_PROMPT + memoria_testo

    formatted_messages = [{"role": "system", "content": system_prompt_dinamico}]

    for msg in recent_messages:
        if isinstance(msg, HumanMessage):
            formatted_messages.append({"role": "user", "content": msg.content})
        elif isinstance(msg, ToolMessage):
            formatted_messages.append({
                "role": "tool",
                "content": str(msg.content),
                "tool_call_id": msg.tool_call_id,
                "name": msg.name
            })
        elif isinstance(msg, AIMessage):
            ai_dict = {"role": "assistant", "content": msg.content or ""}
            if msg.tool_calls:
                ai_dict["tool_calls"] = [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": tc["args"] if isinstance(tc["args"], dict) else {}
                        }
                    }
                    for tc in msg.tool_calls
                ]
            formatted_messages.append(ai_dict)

    response = llm.create_chat_completion(
        messages=formatted_messages,
        tools=tools_schema,
        temperature=0.4,
        max_tokens=1024
    )

    choice = response["choices"][0]
    msg_data = choice["message"]
    raw_content = msg_data.get("content") or ""
    tool_calls_data = msg_data.get("tool_calls") or []

    if not tool_calls_data:
        qwen_matches = re.findall(
            r"<tool_call>\s*<function=([a-zA-Z0-9_]+)>\s*(.*?)\s*</function>\s*</tool_call>",
            raw_content,
            re.DOTALL
        )
        for fn_name, fn_args in qwen_matches:
            parsed_args = parse_qwen_parameters(fn_args)
            tool_calls_data.append({
                "id": f"call_{uuid.uuid4().hex[:8]}",
                "type": "function",
                "function": {
                    "name": fn_name.strip(),
                    "arguments": parsed_args
                }
            })

    lc_tool_calls = []
    for tc in tool_calls_data:
        args = tc["function"]["arguments"]
        if isinstance(args, str):
            args = parse_qwen_parameters(args)
        lc_tool_calls.append({
            "name": tc["function"]["name"],
            "args": args,
            "id": tc.get("id", f"call_{uuid.uuid4().hex[:8]}")
        })

    thought_text = ""
    reply_text = raw_content

    if "</think>" in raw_content:
        parts = raw_content.split("</think>", 1)
        thought_text = parts[0].replace("<think>", "").strip()
        reply_text = parts[1].strip()

    reply_text = re.sub(r"<tool_call>.*?</tool_call>", "", reply_text, flags=re.DOTALL).strip()

    ai_message = AIMessage(
        content=reply_text,
        tool_calls=lc_tool_calls,
        additional_kwargs={"thought": thought_text}
    )
    return {"messages": [ai_message]}

# Creazione del grafo LangGraph
builder = StateGraph(MessagesState)
builder.add_node("chatbot", call_model)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "chatbot")
builder.add_conditional_edges("chatbot", tools_condition)
builder.add_edge("tools", "chatbot")

memory = MemorySaver()
agent_app = builder.compile(checkpointer=memory)

THREAD_CONFIG = {"configurable": {"thread_id": "sessione_push_to_talk"}}

# ==========================================
# 3. HELPER: SINTESI VOCALE NEURALE (EDGE-TTS)
# ==========================================
async def generate_speech_audio(text: str) -> bytes:
    """Genera audio neurale realistico con edge-tts."""
    clean_voice_text = re.sub(r"[\*\_#\n]", " ", text)
    clean_voice_text = re.sub(r"[^\w\s\.,!\?']", "", clean_voice_text).strip()
    if not clean_voice_text:
        clean_voice_text = "D'accordo."

    communicate = edge_tts.Communicate(clean_voice_text, VOICE_NAME)
    audio_stream = io.BytesIO()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio_stream.write(chunk["data"])
    return audio_stream.getvalue()


def process_agent_turn(input_message: str) -> Tuple[str, List[str]]:
    """Esegue il grafo LangGraph per un messaggio."""
    final_reply = ""
    executed_tools = []

    for step in agent_app.stream(
        {"messages": [HumanMessage(content=input_message)]},
        config=THREAD_CONFIG,
        stream_mode="updates"
    ):
        if "chatbot" in step:
            msg = step["chatbot"]["messages"][-1]
            if msg.content:
                final_reply = msg.content
            if msg.tool_calls:
                for tc in msg.tool_calls:
                    executed_tools.append(f"{tc['name']}({tc['args']})")
                    print(f"⚙️ [Tool]: {tc['name']}({tc['args']})")

    print(f"🤖 [Risposta Agente]: {final_reply}")
    return final_reply, executed_tools


# ==========================================
# 4. FASTAPI ENDPOINTS
# ==========================================
app = FastAPI(title="Alchemist HAT Voice Server")

@app.post("/chat_voice")
async def chat_voice(audio_file: UploadFile = File(...)):
    """Riceve l'audio dell'utente, trascrive con Whisper 'small' + vocabolario, genera risposta e audio neurale."""
    audio_bytes = await audio_file.read()
    temp_wav_in = f"/tmp/input_{uuid.uuid4().hex}.wav"
    with open(temp_wav_in, "wb") as f:
        f.write(audio_bytes)

    # Trascrizione con Whisper 'small' guidato dal contesto alchemico
    segments, _ = whisper_stt.transcribe(
        temp_wav_in,
        language="it",
        beam_size=5,
        initial_prompt=VOCABOLARIO_ALCHEMICO
    )
    user_text = " ".join([s.text for s in segments]).strip()
    if os.path.exists(temp_wav_in):
        os.remove(temp_wav_in)

    print(f"\n🎤 [Trascrizione Umano]: {user_text}")
    if not user_text:
        return Response(content=b"", status_code=204)

    final_reply, executed_tools = process_agent_turn(user_text)

    # Sintesi vocale neurale realistica
    audio_bytes_out = await generate_speech_audio(final_reply)

    safe_user = user_text.replace("\r", " ").replace("\n", " ").encode("utf-8").decode("latin-1", "ignore")
    safe_reply = final_reply.replace("\r", " ").replace("\n", " ").encode("utf-8").decode("latin-1", "ignore")
    safe_tools = ", ".join(executed_tools).replace("\r", " ").replace("\n", " ").encode("utf-8").decode("latin-1", "ignore")

    headers = {
        "X-User-Text": safe_user,
        "X-Agent-Reply": safe_reply,
        "X-Tools-Used": safe_tools
    }
    return Response(content=audio_bytes_out, media_type="audio/mpeg", headers=headers)


@app.post("/proactive_scaffold")
async def proactive_scaffold():
    """Innescato dopo inattività: consulta il calderone e stimola l'utente con scaffolding vocale."""
    print(f"\n⏳ [Richiesta di Proattività ricevuta: inattività di {TEMPO_INATTIVITA_SECONDI}s]")
    stato_attuale = guarda_calderone.invoke({})
    
    messaggio_evento = (
        f"[EVENTO DI SISTEMA - INATTIVITÀ DELL'UTENTE]\n"
        f"L'utente è rimasto in silenzio per {TEMPO_INATTIVITA_SECONDI} secondi senza darti istruzioni.\n"
        f"Ecco lo stato attuale del calderone:\n{stato_attuale}\n"
        f"Intervieni spontaneamente da compagno di squadra attento: fai un'osservazione "
        f"breve, costruttiva e cordiale basata su questo stato per sbloccarlo o chiedergli "
        f"cosa dice il ricettario per il prossimo passo. Non essere pressante."
    )

    final_reply, executed_tools = process_agent_turn(messaggio_evento)
    audio_bytes_out = await generate_speech_audio(final_reply)

    safe_reply = final_reply.replace("\r", " ").replace("\n", " ").encode("utf-8").decode("latin-1", "ignore")
    safe_tools = ", ".join(executed_tools).replace("\r", " ").replace("\n", " ").encode("utf-8").decode("latin-1", "ignore")

    headers = {
        "X-Agent-Reply": safe_reply,
        "X-Tools-Used": safe_tools
    }
    return Response(content=audio_bytes_out, media_type="audio/mpeg", headers=headers)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)