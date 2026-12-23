# Configure provider credentials on the Intel macOS and Windows VMs

Set credentials independently on each VM in the account that will run RStudio. Use the keys issued for that VM's approved provider account or project. Leave the existing Pop!_OS credentials where they are.

Use a short local store parent for the Windows V3 cases so the original receipt paths fit the verified Windows runtime's hard-link limit. For example, select a short directory under the account's user profile on NTFS and record that exact location before preparation.

1. In a private editor in the VM, open the user startup file at the path shown by `path.expand("~/.Renviron")` in R. Create it there if absent. Follow the existing institution-approved secret-storage practice. For an environment file, restrict it to your VM user. On macOS a user-owned file can use mode `0600`. On Windows use the user profile's private permissions and keep it outside project folders, shared drives and synced folders.
2. Add the applicable variable names and their values privately. Use `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, and one of `GOOGLE_API_KEY` or `GEMINI_API_KEY` for the generative cases. For a separately approved TypeSafe Decisions case use `TYPESAFE_API_KEY`. A project-level `.Renviron` takes precedence over the user file, so open the local study project from a directory that uses the approved startup configuration. Use the planned project and standard price class for each provider.
3. Restart RStudio in that VM. With the reviewed backend selected by the study setup, run the local presence check below. Confirm the expected provider and variable names and readiness status. Keep values out of scripts, history, transcripts, project files, and evidence.

```r
rubricLLM::rubricllm_auth_status(require = c("openai", "anthropic", "gemini"))
# For a separately scheduled TypeSafe case:
# rubricLLM::rubricllm_auth_status(require = "typesafe")
```

The check records configuration presence without contacting providers. Record only OS/R/backend identity, configured providers and the owner confirmation that these keys belong to the intended account and terms. The named tranche approval controls the first provider call.

Before using an approval with a UTC expiry, compare the guest clock with the trusted host clock. On either VM, run `format(Sys.time(), "%Y-%m-%dT%H:%M:%SZ", tz = "UTC")` in R. Repeat after a restart or resume. If UTC differs materially, synchronize the guest before recording any approval or provider timestamps. The offline Windows test VM has previously reported an eight-hour offset.
