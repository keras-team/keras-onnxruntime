import sys

filepath = "/Users/laxmareddyp/Desktop/Keras_Hub/env/lib/python3.12/site-packages/keras/src/backend/__init__.py"
with open(filepath, "r") as f:
    content = f.read()

new_content = content.replace(
    'except ImportError:',
    'except ImportError as e:\n        import traceback; traceback.print_exception(type(e), e, e.__traceback__)'
)

with open(filepath, "w") as f:
    f.write(new_content)
