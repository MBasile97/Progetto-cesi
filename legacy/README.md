# Demo dell'alchimista (legacy)

Prima versione mostrata alla professoressa: un unico nodo LLM con i tool del calderone,
senza le 4 fasi. Resta qui solo come riferimento e non va modificata.
Lo stato esatto della demo è anche nel tag git `demo-alchimista`.

- `app.py`: versione da terminale.
- `server.py` + `world.py`: server vocale FastAPI (Whisper, Qwen 27B con llama-cpp, edge-tts).
- `requirements.txt`: dipendenze della demo.

Per avviarla: entrare in `legacy/` e lanciare `python server.py`.
Il modello viene cercato in `./Qwen3.8-27B-UD-IQ4_XS.gguf`, quindi va creato un link:
`ln -s ../Qwen3.8-27B-UD-IQ4_XS.gguf .`
