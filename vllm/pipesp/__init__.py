"""Pipelined Sequence Parallelism (PipeSP) prefill.

Each vLLM worker process carries a daemon sidecar process responsible for KV
cache transfer; this package contains the daemon main loop (daemon_stub), launch
and teardown (daemon_launcher), message protocol (messages), SP split
description (spec), macro scheduler (macro_instance), daemon state
(worker_state), message dispatch (daemon_handlers), pull orchestration
(daemon_pull), synchronous client (client), instance entrypoint
(instance_entrypoint), and the HTTP frontend (api_server).
"""
