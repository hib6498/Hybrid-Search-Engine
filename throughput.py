import random
from locust import HttpUser, task, between

SAMPLE_QUERIES = [
    "how to reverse a list in python",
    "null pointer exception java",
    "javascript async await not working",
    "sort dictionary by value",
    "connect to database using python",
    "what is a closure in javascript",
    "how to read a file in python",
    "difference between list and tuple",
    "how to merge two dictionaries",
    "fix index out of bounds error",
    "python list comprehension example",
    "how to use regex in python",
    "sql left join vs inner join",
    "remove duplicates from list python",
    "how to handle exceptions in java",
]

class SearchUser(HttpUser):
    wait_time = between(0.5, 2)   # simulates real user think time

    @task(3)
    def hybrid_search(self):
        self.client.post("/search", json={
            "query": random.choice(SAMPLE_QUERIES),
            "top_k": 5,
            "mode": "hybrid"
        })

    @task(1)
    def semantic_search(self):
        self.client.post("/search", json={
            "query": random.choice(SAMPLE_QUERIES),
            "top_k": 5,
            "mode": "semantic"
        })

    @task(1)
    def keyword_search(self):
        self.client.post("/search", json={
            "query": random.choice(SAMPLE_QUERIES),
            "top_k": 5,
            "mode": "keyword"
        })

    @task(1)
    def health_check(self):
        self.client.get("/health")