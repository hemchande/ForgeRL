"""Publish a durable task request; usable from a Kubernetes CronJob."""
import argparse
import asyncio
import json
import os
import uuid
import aio_pika

async def submit(queue,payload):
    job_id = uuid.uuid4().hex
    connection = await aio_pika.connect_robust(os.environ["AMQP_URL"])
    async with connection:
        channel = await connection.channel(publisher_confirms=True)
        await channel.declare_queue(queue,durable=True)
        await channel.default_exchange.publish(
            aio_pika.Message(json.dumps({"job_id":job_id,"payload":payload}).encode(),
            delivery_mode=aio_pika.DeliveryMode.PERSISTENT),
            routing_key=queue, mandatory=True)
    return job_id

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("queue")
    p.add_argument("payload")
    a=p.parse_args()
    print(asyncio.run(submit(a.queue,json.loads(a.payload))))
