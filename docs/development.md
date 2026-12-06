# Developer guide

This page is for contributors changing CarNet or its documentation. To use CarNet for a calculation, see [Installation](installation.md) or [Train and evaluate a model](training/train-and-evaluate.md).

## Check a local change

In the downloaded CarNet directory, install the tools used by the project’s tests and run the checks relevant to your change. For changes to data handling or training:

~~~bash
python -m pip install -e ".[test,dev]"
python -m pytest tests/data tests/training
~~~

The book uses Jupyter Book 2 and MyST Markdown. Install the book tools in your CarNet environment with `python -m pip install 'jupyter-book==2.1.5' ipykernel`. To preview the book and run its notebook cells:

~~~bash
cd docs
jupyter-book start --execute
~~~

To check links and build a static copy, run `jupyter-book build --html --execute --strict` from the same directory. Open the generated site under `_build/html/`.

## Add or update a worked example

Open with one or two short paragraphs about the scientific task and what the reader will learn. Introduce files and commands once the reader knows what they are for. Use a short example for the part they need to try. Link to a working configuration when it already supplies the other settings.

Write the page in MyST Markdown and add it to the table of contents in `docs/myst.yml`. State the starting directory for shell commands. Keep reusable configuration files under `docs/examples/` and put checkpoint models, logs, and trajectories in a separate run directory.

The data preparation and elastic tensor pages contain executable MyST cells. The [training guide](training/train-and-evaluate.md) uses the bundled SiC dataset. To check the [ASE example](simulation/ase.md), export the SiC checkpoint as a [frozen model](simulation/frozen-inference.md) and run the energy and force calculation on an NVIDIA GPU.
