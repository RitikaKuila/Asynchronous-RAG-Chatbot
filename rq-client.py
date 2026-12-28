
from redis import Redis
from rq import Queue

from queues.worker import process_query

# Connect to Redis
redis_connection = Redis(
    host="localhost",
    port=6379,
    db=0
)

# Create queue
task_queue = Queue(
    "rag_queue",
    connection=redis_connection
)

# Get user query
query = input("Enter your question: ")

# Send query to background worker
job = task_queue.enqueue(process_query, query)

print("Job submitted successfully!")
print("Job ID:", job.id)
