# Untwisted

## vLLM without the pain

vLLM is powerful software, but it is complicated to use, and not always optimized for use on less capable hardware than what you would find in a datacenter. Untwisted exists to bridge that gap. It provides a management UI and inference endpoint with the following features:

- Automatic GPU management: monitoring of shared-use cards, and the ability to declare slots for multiple engines to run across multiple cards, single cards, or fractions of individual cards.
- A guidance system, with a built-in catalog of models known to work well with available EXL3 quants, which gathers high-level requirements (performance, quality, context length, concurrency, etc.) and records these bundles of requirements as a stored list of model configurations.
- A fitting system, which takes those stored model configurations and runs tests to determine the best final configuration to reach them on the currently available hardware.
- An adapter (LoRA) catalog, scanned regularly from the hub, which allows the in-app browsing and selection of compatible LoRAs to be applied to the model configurations, and served concurrently in a single engine as variants of the base model.
- A mode system, in which adapters, sampling parameter sets, and chat templates can be bundled together under named configurations, also concurrently served as variants of the base model.
- A storage management interface.
- A built-in OpenAI endpoint router, which presents all the available models that the system can serve including variants, and routes requests to the appropriate running engine. When configured, it will also start engines on-demand for requests as they happen, with an idle timer auto shutdown.
- Support for LiteLLM-style model discovery, to allow supporting clients and harnesses to automatically enumerate and configure available models according to the available capabilities.
- API key management in the UI; create named API keys, with configurable permissions.
- A friendly dashboard showing overall system status and the ability to manually start and stop engines.

## vLLM on systems normal people can run

Untwisted embeds a vLLM engine based on [vllm-exl3-plugin](https://github.com/yeasah/vllm-exl3-plugin), which provides the following serving benefits on top of vLLM:

- EXL3 quantization support, a best-in-class memory efficient format from [exllamav3](https://github.com/turboderp-org/exllamav3), which allows models of all sorts to be loaded into smaller VRAM at much higher quality than typical quantizations provide at similar bitrates.
- A three-tier MoE expert cache for EXL3 MoE checkpoints, which allows much larger MoE models to fit into smaller cards without a large loss of performance.
- Automatic host RAM offload of multimodal encoders, at very little performance cost.
- Automatic on-the-fly quantization of unquantized embeddings, and automatic host RAM offload of embeddings.
- Additional tuning and fixes focused on vLLM use at smaller VRAM sizes.

## Security on the hub

The huggingface hub has an incredibly wide array of open weights to explore and use, but it's also a bit of a jungle, with few real controls on trust. Prompt injection leading to malicious action and quantizations or adapters embedding unsafe behavior are real risks. This project adds some safeguards that make it a little safer to use than usual:

- Where possible, files that should not be modified by a quantization are served from the base model directly (i.e. chat template). This both reduces an unnecessary trust relationship, and also allows the quantized model to be served with the latest non-weight improvements from the base model's publisher.
- The model catalog makes an effort to include only quantizations from trustworthy EXL3 providers; primarily `turobderp` (the author of the EXL3 format itself) and `yeasah` (the author of this project)
- The built-in hub browser for LoRAs identifies which ones bundle a chat template, and allows the review of those as compared to the base model's, and manual acceptance or refusal. LoRAs can be one of the riskier products on the hub (in that they imply nearly as much a trust relationship as the base model itself) and the hub browser includes a reminder of this fact to be vigilant about trusting the publisher of all the components served, LoRAs and chat templates included.
- Nothing is ever updated from the hub without manual approval. The situation on the hub is that anyone with an access token that provides publish permissions on a repository can publish an update with any content they wish, with no code signing or any other kind of protection. To avoid that implicit ongoing exposure, everything served stays exactly as it was when initially downloaded, and updating is an explicit operation that allows manual review of changes including commit logs before explicit approval. This also ensures that working configurations will stay working exactly as they were when initially configured until an explicit decision to change is made.

## What about finetuned models, or abliterations?

The catalog generally includes base models only, for reasons of trust and provenance, and because quality EXL3 quantizations for alternative models are sparsely available. Many things that finetuned models provide can be and are expressed as LoRAs on the hub; there is at least one uncensored LoRA available for most of the popular models, and these can be found in the 'uncensored' category in the hub section of the modes pane during model creation.

Using an adapter for these kinds of things provides other benefits:
- Disk space: only the base model quant needs to be stored; each adapter is a much smaller difference applied to that model.
- Concurrent serving: the system will provide access to both the original model as well as every adapter selected, served from the same running engine, so it's possible to quickly switch between an abliterated and normal version of the same model.

and one real cost:
- Additional VRAM consumption to hold the adapter weights. This can be insignificant or more substantial depending on the adapter, and an estimate of the cost is provided when configuring it in the model editor.

Currently the system is limited to CUDA devices only, Compute Capability 7.5 or newer (which for consumer devices includes GTX 16xx and RTX 2xxx through current)

# Installation

This container may be used with or without docker compose. Compose makes some aspects easier to manage and is recommended, but either way works.

An example docker command line:

```
docker run --device nvidia.com/gpu=all --ipc=host --init \
    -p 127.0.0.1:8080:8080 -p 8020:8020 \
    -v untwisted-data:/data \
    -v untwisted-cache:/root/.cache \
    -v untwisted-models:/root/.cache/huggingface \
    --name untwisted yeasah/vllm-untwisted:latest
```

And the equivalent docker compose file:

```
services:
  untwisted:
    image: yeasah/vllm-untwisted:latest
    ports:
      - "127.0.0.1:${MANAGER_PORT:-8080}:8080"
      - "${ROUTER_PORT:-8020}:8020"
    environment:
      - HF_TOKEN=${HF_TOKEN:-}
    volumes:
      - untwisted-data:/data
      - untwisted-models:/root/.cache/huggingface
      - untwisted-cache:/root/.cache
    ipc: host
    init: true
    stop_grace_period: 60s
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]

volumes:
  untwisted-data:
  untwisted-cache:
  untwisted-models:
```

## Configuration notes

There are three volumes defined above:
 - `untwisted-data`: This stores the untwisted database. It is small, and represents the configuration of the system.
 - `untwisted-cache`: This stores the cached information used by vLLM and the rest of the system. This can be discarded at any time and everything will be recreated as needed, but the information stored there helps the engines launch much faster after the initial runs.
 - `untwisted-models`: This stores the downloaded language models; this is the large volume. If the system has an external existing huggingface cache that you wish it to share, replace this volume with a bind mount from the shared cache to the same internal location. NOTE: bind mounts can have lower performance, especially on Windows (WSL2) platforms. Attempting to use a shared huggingface cache with large MoEs that require the expert cache is *not recommended*.

## Initial setup

There is no default account or initial unprotected account creation period: on initial startup an account must be created explicitly before the management interface can be used.

This is accomplished with the following command within the container:

`untwisted user add {desired_username}`

where `{desired_username}` is the username you wish to log in with. It will prompt you for a password, and a confirmation, and after this point you will be able to do all further management through the management UI (unless you should forget your username or password)

Running commands in an active container can be done in a number of different ways; for a docker compose deployment, the following can be used:

`docker compose exec untwisted untwisted user add {desired_username}`

If you ran via `docker run`, something like this:

`docker exec -it untwisted untwisted user add {desired_username}`

And if you run under Docker Desktop, there is an exec interface in that UI in which you can run interactive commands there.

# Usage

By default the management interface is served on port 8080, and the OpenAI-compatible inference endpoint on 8020. Once the container is started, bring up the management interface by going to:

http://localhost:8080/

(or whatever port you selected if you changed it from the default)

Log in with the credentials created earlier, and a tabbed interface will appear, with the following sections:

### Dashboard

This section shows a summary of the hardware status, any running engines, and allows the manual starting and stopping of engines.

### GPUs

This section gives more detailed information about the available GPU hardware, including information about how much external use the GPU has seen to aid in the selection of a safe amount of GPU memory to restrict the system to. This is presented in a color coded bar, with a sliding pointer to allow the selection of the cap.

Additionally, the system slots are defined here. A slot represents a GPU resource: it can be on a specific card, a span of several cards, or any card that fits the slot, and it is defined as a fraction of the card (or card group)'s total available space.

This way, slots can be defined to allow different situations of concurrent engines, for example:

- A slot spanning 2 whole GPUs for large models
- A slot sized to a single whole GPU, which can be run on any available card.
- A half-card sized slot, for which two could run simultaneously on a single card.
- Other combinations: a quarter sized slot and a three quarter sized slot for example, to pair a small engine with a larger engine simultaneously on a single card.

If no slots are defined, the system defaults to a single global slot for engines to run on.

### Models

This page is where the models that can be run are defined. None exist by default; pressing the "Add new model" button will bring up a guided process that allows the creation of a model that will be added to the list. Once a base model is selected from the catalog of supported models, the guiding process collects a set of requirements: context length, concurrency, etc.

The first few panes of the model creation process are about basic properties of what will be served: the model itself, the basics of how it will be used, any adapters or modes that are desired, etc. Once those basics are defined, the 'priorities' pane is where the fitter gets its most important information that it uses to make the best possible fit for your needs.

The priorities pane is an ordered list of soft requirements, listed in order of importance: the most important first, the least important last. Each priority can be one of several types:

- Context: directly specifies a target minimum context size, in tokens
- Quality: specifies a target minimum quality, measured by raw bitrate, or one of the more advanced quality metrics when evaluation data is available for the selected model
- Performance: specifies a target decode performance, in percent of the base model when fully resident. Various things factor into this: the expert cache can allow larger MoE models to fit on cards at a certain performance cost; different KV quant types have different performance costs; draft models can be included that can increase performance in some cases. The fitter considers all these things holistically when fitting to a target.
- Concurrency: specifies a desired minimum concurrency, including control on the total KV space as a multiplier of the fit's context.
- KV precision: specifies a minimum target for KV precision, out of the currently supported datatypes.

There is a default series of priorities which should be a decent starting point; the default priorities can be changed or reordered, and additional priorities added; this way it is possible to express something like "a minimum of 32K context, prioritizing quality up to 4.00 bpw, then more context up to 256K, and after that the best possible performance", and the fitter can take that information and find the configuration that best meets those requirements given the available hardware. If you have multiple slots defined, it will find the best fit for each size, so you can have a half-GPU and whole-GPU version of the same model, from the same set of priorities.

Once the model is created, it must be fit before use, which can be done immediately as the last step of the model creation process, or later at any time from the models page. If something changes: the model definition is edited, the size of a slot changes, etc. the model will have its affected fits marked as stale, and may be inaccessible until they are re-fit.

Additionally hand-made static configurations can be added here; these have none of the guidance, fitting and protection benefits offered by the system, but are a very quick way to get a model running if you know an exact vLLM configuration that will work.

### Storage

  The storage tab shows the local model cache: this is the large file storage where the downloaded models will be stored. The fitting process may have to download several different versions of a model before it finds the best option; versions that were downloaded but not ultimately used will be shown as such in this interface, and can be pruned here to reclaim the space.

### Settings

  The settings tab handles all the system-level settings: API keys, engine auto-start options, management interface account management, etc.
