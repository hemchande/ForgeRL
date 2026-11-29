# Queue and scheduled bindings

Install requirements.runtime.txt. Run RabbitMQ with durable storage and set AMQP_URL.
Run the rollout consumer on a trusted Docker-capable host with the world image and inference endpoint configured:

```sh
FORGERL_TASK=rollout FORGERL_QUEUE=rollout-tasks python -m forgerl.task_queue
python -m forgerl.task_submit rollout-tasks '{"task_id":"divide","model":"mock"}'
```

The consumer publishes a persistent result to rollout-tasks.results before acknowledging the input. A crash between publishing and acknowledgment can produce duplicates; job_id is a correlation identifier, not a deduplication guarantee. Failed messages are rejected without requeue; configure a dead-letter policy before production. No automatic retries or job status database yet. Multiple consumers can share the queue, but local artifacts need shared persistent storage to be accessible across workers.

The submit module can be invoked by a Kubernetes CronJob using the same worker image. CronJob scheduling is not exactly once. The example bindings YAML is a design contract only; no operator/compiler consumes it yet. The container image does not have sandbox execution access, so run rollout consumers on the host until a remote sandbox backend is available.

HTTP invocation remains synchronous. Queue submission is asynchronous and returns a job ID after broker confirmation. No broker integration test has been run yet.
