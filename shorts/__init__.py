"""Short-form video pipeline: ingest footage and photos, build 9:16 videos, check them, fix them, deliver them.

The parts that grow are plugin packages, one module per plugin, found automatically:

  shorts/checks/    measure a finished video           (@check in shorts.checks)
  shorts/fixes/     repair what a check found          (@fix in shorts.fixes)
  shorts/formats/   turn assets into a Timeline        (@video_format in shorts.formats)
  shorts/sources/   bring footage and photos in        (@source in shorts.sources)
  shorts/commands/  command line subcommands           (register(sub) and run(args))

See docs/PIPELINE.md before adding one.
"""
