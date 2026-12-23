# Course Presentation Archive

The interactive explorer and videos are preserved from the original course
presentation. They are not part of the research reproduction workflow. Read
the [project README](../README.md) and [technical report](../docs/3W_REPORT.pdf)
for the study and its evidence.

- [Offline explorer](explorer/index.html): open `archive/explorer/index.html`
  from a local checkout. It uses its archived `benchmark_data.js` snapshot.
- [Demo](videos/Demo.mp4) and [technical walkthrough](videos/Technical%20walkthrough.mp4).
- [Original exporter](explorer/build_demo.py): optional. From the repository
  root after generating `runs/`, run it with the existing project environment:

  ```powershell
  $env:PYTHONPATH = 'src'
  & ./.venv/Scripts/python.exe -m archive.explorer.build_demo data/raw/3w-benchmark2/data
  ```
