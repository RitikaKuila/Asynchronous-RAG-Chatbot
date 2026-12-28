from dotenv import load_dotenv
load_dotenv()
from fastapi import FastAPI, Query
from redis import Redis
from rq import Queue


# Import process_query function
from queues.worker import process_query

app = FastAPI()

# Connect to Redis
redis_connection = Redis(
    host="localhost",
    port=6379,
    db=0
)

# Create Redis Queue
task_queue = Queue(
    "rag_queue",
    connection=redis_connection
)


@app.get("/")
def root():
    return {"status": "Server is up and running"}


@app.post("/chat")
def chat(
    query: str = Query(..., description="The chat query of user")
):
    # Add query to background queue
    job = task_queue.enqueue(process_query, query)

    return {
        "status": "queued",
        "job_id": job.id
    }

