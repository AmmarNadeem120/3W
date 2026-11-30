# Configuration

`3w_source.json` freezes the external repository commit, notebook hash, and all
four multipart archive hashes used by this branch.

`3w_main_model.json` stores the selected short-window score and borderline
alarm screen. It includes the simulation dataset and calibration digests.
The main runner consumes this configuration directly.

`3w_extension_split.json` defines the development, validation, and test wells
for the course extension. The split audit verifies the candidate-data
fingerprint and checks that all eligible wells are assigned exactly once.
