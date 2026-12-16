from functools import lru_cache
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from kavi import Kavi, load

app=FastAPI(title='Ask Kavi')
UI_FILE=Path(__file__).parent/'static'/'index.html'

@lru_cache(maxsize=1)
def engine(): return Kavi(load(),'azure')

class Question(BaseModel):
    question: str=Field(min_length=1,max_length=2000)
    graph: bool=True

@app.get('/',include_in_schema=False)
def home():
    return FileResponse(UI_FILE)

@app.post('/ask')
def ask(body:Question):
    try: return engine().ask(body.question,body.graph)
    except Exception as exc: raise HTTPException(503,'Retrieval or generation unavailable; inspect server configuration') from exc
