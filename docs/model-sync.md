# Scheduled model downloads

Keep a host's model files current from a NixOS configuration, without a
mounted store or a manual `gufo model install`. [Install](install/README.md) covers
the model files themselves.

Import `gufo.nixosModules.model-sync` from your Gufo flake input:

```nix
{
  imports = [ gufo.nixosModules.model-sync ];
  services.gufo-model-sync = {
    enable = true;
    models = [ "qwen27-q4" "qwen3-asr" ];
    onCalendar = "daily";
    randomizedDelaySec = "30m";
  };
}
```

Only the calendar timer starts sync; activation and boot do not start it or
catch up missed runs. It installs missing models and calls `gufo model update`
for installed ones, following the files pinned by their local extensions.
It never installs extensions or starts Gufo; `clean = true;` also deletes what
`models` does not need.
llama-swap can launch Gufo independently using `--model <ID>`.

The default account is `gufo` and the model directory is `/var/lib/gufo/models`.
Set `user`, `group` and `directory` to share readable files with your inference
process; give that process the same `GUFO_MODELS_DIR`.

Evaluation rejects IDs that no extension built into `package` offers. To sync
an external extension's model, [compile it in](extensions.md#compiling-an-extension-in)
and pass that package as `package`. Each run still checks `gufo model list --json`
before downloading. For custom deployment hooks, `gufo.lib.mkModelSync {
inherit pkgs; models = [ "qwen27-q4" ]; }` returns the same executable without
configuring a service or timer.
