import sys

filepath = "/Users/laxmareddyp/Desktop/Keras_Hub/env/lib/python3.12/site-packages/keras/src/backend/__init__.py"
with open(filepath, "r") as f:
    content = f.read()

new_content = content.replace(
    'raise ValueError(f"Unable to import backend : {backend()}")',
    'import traceback; traceback.print_exc(); raise ValueError(f"Unable to import backend : {backend()}")'
)

with open(filepath, "w") as f:
    f.write(new_content)
