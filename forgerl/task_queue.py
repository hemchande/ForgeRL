"""RabbitMQ binding. Acknowledge only after handler and result publication."""
import asyncio
import json
import os
import aio_pika
from .task_runtime import Dispatcher
from .task_handlers import registry
from .task_services import Services, LocalArtifacts

async def main():
    name = os.environ["FORGERL_TASK"]
    queue_name = os.environ["FORGERL_QUEUE"]
    services = Services(LocalArtifacts(os.getenv("FORGERL_ARTIFACTS","artifacts")))
    dispatcher = Dispatcher(registry, services, [name])
    connection = await aio_pika.connect_robust(os.environ["AMQP_URL"])
    async with connection:
        channel = await connection.channel(publisher_confirms=True)
        await channel.set_qos(prefetch_count=registry.tasks[name].concurrency)
        queue = await channel.declare_queue(queue_name,durable=True)
        results = await channel.declare_queue(queue_name+".results",durable=True)
        async def consume(message):
            async with message.process(requeue=False):
                request = json.loads(message.body)
                result = await dispatcher.dispatch(name,request["payload"])
                await channel.default_exchange.publish(
                    aio_pika.Message(json.dumps({"job_id":request["job_id"],"result":result}).encode(),
                    delivery_mode=aio_pika.DeliveryMode.PERSISTENT),
                    routing_key=results.name, mandatory=True)
        await queue.consume(consume)
        await asyncio.Future()

if __name__ == "__main__":
    asyncio.run(main())
