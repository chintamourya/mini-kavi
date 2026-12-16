import asyncio
import json
import logging
from functools import lru_cache
from pathlib import Path
from threading import Event, Lock
from time import perf_counter

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from kavi import BOOKS, Kavi, load
from cloud import GenerationResponseError

app=FastAPI(title='Ask Kavi')
UI_FILE=Path(__file__).parent/'static'/'index.html'
_engine_lock=Lock()

@lru_cache(maxsize=1)
def _engine():
    # Index explicitly with index_books.py --upload; never ingest on a web request.
    return Kavi(load(),'azure',prepare_cloud=False)

def engine():
    with _engine_lock:
        return _engine()

class Question(BaseModel):
    question: str=Field(min_length=1,max_length=2000,pattern=r'\S')
    graph: bool=True
    conversation_id: str | None=Field(default=None,min_length=1,max_length=128)

@app.get('/',include_in_schema=False)
def home():
    return FileResponse(UI_FILE)

@app.get('/passages/{passage_id}')
def passage(passage_id:str):
    source=engine().byid.get(passage_id)
    if source is None:
        raise HTTPException(404,'Passage not found')
    from dataclasses import asdict
    edition=BOOKS[source.id.split(':',1)[0]][0]
    return {**asdict(source),'edition_url':f'https://www.gutenberg.org/ebooks/{edition}'}

@app.post('/ask')
def ask(body:Question):
    try:
        return engine().ask(
            body.question,
            body.graph,
            conversation_id=body.conversation_id,
            semantic_route=True,
        )
    except Exception as exc:
        logging.exception('Ask Kavi request failed')
        raise HTTPException(503,'Retrieval or generation unavailable; inspect server configuration') from exc

@app.post('/ask/stream')
async def ask_stream(body:Question):
    async def events():
        loop=asyncio.get_running_loop()
        queue=asyncio.Queue()
        stopped=Event()
        started=perf_counter()

        def emit(kind,data):
            if stopped.is_set():
                raise InterruptedError('Browser disconnected')
            loop.call_soon_threadsafe(queue.put_nowait,(kind,data))

        def run():
            try:
                result=engine().ask(body.question,body.graph,
                                    conversation_id=body.conversation_id,on_event=emit,semantic_route=True)
                emit('done',{**result,'elapsed_ms':round((perf_counter()-started)*1000)})
            except InterruptedError:
                pass
            except GenerationResponseError:
                logging.exception('Ask Kavi draft validation failed')
                if not stopped.is_set():
                    emit('error',{'message':'I could not verify this draft against the source passages. Please try again; the unchecked draft has been removed.'})
            except Exception:
                logging.exception('Ask Kavi streaming request failed')
                if not stopped.is_set():
                    emit('error',{'message':'Retrieval or generation unavailable. Please try again.'})

        worker=asyncio.create_task(asyncio.to_thread(run))
        try:
            yield 'event: status\ndata: {"message":"Opening your question…"}\n\n'
            while True:
                try:
                    kind,data=await asyncio.wait_for(queue.get(),timeout=15)
                except asyncio.TimeoutError:
                    yield ': keep-alive\n\n'
                    continue
                yield f'event: {kind}\ndata: {json.dumps(data,ensure_ascii=False)}\n\n'
                if kind in ('done','error'):
                    break
        finally:
            stopped.set()
            # An in-flight SDK request has its own timeout; no more draft callbacks
            # or repair calls proceed after the browser disconnects.
            worker.cancel()

    return StreamingResponse(events(),media_type='text/event-stream',headers={
        'Cache-Control':'no-cache, no-transform', 'X-Accel-Buffering':'no',
    })
