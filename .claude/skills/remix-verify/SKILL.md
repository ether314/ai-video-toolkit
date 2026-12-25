---
name: remix-verify
description: Check a remix before handing it over - voices against the script, captions and picture, and voice timing against when mouths move. Use before calling any remix video finished, and when a command exits with code 3.
---

# The check

`remix <command>` below means `docker compose -f remix/compose.yaml run --rm remix <command>`, from the repository root.

```
remix verify <slug> --name <remix>
remix verify <slug> --name <remix> --frames-ok    # only after reading every sheet in check/
```

A prompt-made video has its own check: `remix make check <slug> --aspect 16:9 [--frames-ok]`.

**Never hand over, call finished or approve a video that has not passed.** Commands that make a video run the check
themselves and exit 3 when it fails.

- `--frames-ok` says that you read the frame sheets against the script. Read them first: captions and action, shot
  by shot. It is never a way past a failure.
- Voices that start or stop away from the original speech: `remix lines ... --anchor`, then `remix voices ... --redo <ids>`.
- "Spoken from a different version of the script": run `remix voices` again.
- A problem in one shot of a restyle: correct that shot under `shots` in `look.json` and run `restyle` again.

Report what failed in the check's words. Do not describe a video as checked when the check was deferred.
