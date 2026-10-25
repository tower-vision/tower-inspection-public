"""Detection flow: train a YOLO detector, propose boxes, evaluate.

Model proposals are NEVER annotations. They go to the annotation tool as
pre-annotations; only what a person reviews and approves reaches the master JSONs.
"""
