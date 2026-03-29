# PyPEG

A simple PEG (Parsing Expression Grammar) parser combinator library for Python.

## Installation

To install the latest version from the source:

```bash
pip install .
```

## Usage

```python
import pypeg as p

# Define a parser: "hello" followed by "world"
parser = p.token("hello") >> "world"

# Parse an input string
result = parser(p.ps("hello world"))

if result:
    print(f"Matched: {result.matched}")  # "helloworld"
    print(f"AST: {result.ast}")          # ["hello", "world"]
```

## Development

### Install in Editable Mode

For development, install the package in editable mode so changes are reflected immediately:

```bash
pip install -e .
```

### Running Tests

If you have installed the package (e.g., in editable mode), you can run tests directly:

```bash
python3 -m unittest discover tests
```

Otherwise, you must include `src` in your `PYTHONPATH`:

```bash
PYTHONPATH=src python3 -m unittest discover tests
```

Or, if you have `pytest` installed, it will automatically find the source code due to the configuration in `pyproject.toml`:

```bash
pytest
```

### Building the Package

To build the source distribution and wheel:

```bash
# Install the build tool if you haven't already
pip install build

# Build the package
python3 -m build
```

The build artifacts will be located in the `dist/` directory.

## License

BSD-2-Clause
