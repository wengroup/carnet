# Developer guide

This page is for contributors changing CarNet or its documentation. To use CarNet for a calculation, start with [installation](getting-started/installation.md) or the [SiC quickstart](getting-started/quickstart.md).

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

Start with the calculation readers want to perform, the inputs they need, and what the result will tell them. Use a short example for the part they need to try. Link to a working configuration when it already supplies the other settings.

Write the page in MyST Markdown and add it to the table of contents in `docs/myst.yml`. State the starting directory for shell commands. Keep reusable configuration files under `docs/examples/` and put generated checkpoints, logs, and trajectories in a separate run directory.

The data preparation and elastic tensor pages contain executable MyST cells. The SiC quickstart shows the shell commands for training directly on the bundled dataset. To verify the quickstart and ASE examples, run those commands once and use the resulting checkpoint for both pages.
