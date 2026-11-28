# Stage 1
Goal: Develop an initial inference engine runtime for a linux server

To be built in Rust and run as an executable
We just want a simple server, nothing too fancy

## Core Principles
Clean code: All code is to be readable, necessary and using modern standards
DRY: Don't Repeat Yourself. Use modules, reusable functions, etc
YAGNI: You Ain't Gonna Need It. Keep code simple to get to an MVP
SRP: Single Responsibility Principle. 1 function does 1 task. A file only contains relevant functions

## Architecture
Client -> API -> Scheduler -> Core -> API -> Client

### API
Basic API with a couple of endpoints

- The main endpoint takes in a HTTP request with a text body
- Health check endpoint

The client waiting for the response is acceptable for now.

### Core
Main part of the inference engine
Subparts: tokenizer, model selector, model loader, model executor, kv cache manager
These parts should work as modules and be loosely coupled

### Scheduler
The interesting bit that is engineering focused
For now (stage 1) we will just use First Come, First Served approach and pass through to the core
Really the goal here is to take requests and batch them together
Perhaps event driven architecture is useful here?

## Out of Scope
- An aggressive cache that caches at the inference request level
Ex: "What is capital of France" -> Paris would be cached so another user querying similar searches gets results quickly

- Streaming responses back live

- Proper KV cache management

- Model selector. We will solely use the 1 model for now

- Scheduler algorithm choice