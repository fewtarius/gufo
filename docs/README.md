# Gufo documentation

Gufo is an open-source inference engine for AMD Strix Halo that serves text,
embedding, speech, image, video and music models over OpenAI-compatible APIs.
These pages explain how to install it, run models, and extend it with your own.

## Get started

1. [Install](install.md): container, Debian or Arch Linux package, Nix, source
   or Windows.
2. [Models](models/README.md): what each official model does, the files to
   download and the speed to expect.
3. [Command line](cli.md): the `gufo` commands and their main options.
4. [Server](server.md): the HTTP API, clients, llama-swap and exposure.

## Run it well

- [Cache](cache.md): how Gufo reuses work across requests, and how to size it.
- [Two machines](two-machines.md): serve one model from two Strix Halo machines
  joined by USB4.
- [Scheduled model downloads](model-sync.md): keeping a NixOS host's models
  current on a timer.
- [K/V row codec](kv-codec.md): how a K or V row is stored at `q8_0` and
  `q4_0`, and what a model has to do to read it back.
- [Troubleshooting](troubleshooting.md): diagnostics, logs and common failures.
- [Benchmarks](benchmarks.md): how the published speeds are measured.
- [Versions](versions.md): what a release promises, where it's published and how to follow releases.

## Extend it

- [Extensions](extensions.md): add community models to your Gufo.
- [Writing an extension](writing-extensions.md): port a model of your own.
- [Extension API](extension-api.md): versions and the contracts a provider
  implements.

## About

- [Reference projects](reference-projects.md): the open-source engines Gufo
  builds on.

## Contribute

Developer documentation, design records and per-model evidence live in
[`internal/`](internal/development.md), in the repository only. Start with
[development](internal/development.md) and [testing](internal/testing.md).
