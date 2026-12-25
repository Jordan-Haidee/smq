from time import time
from typing import TYPE_CHECKING, SupportsFloat

if TYPE_CHECKING:
    from tensorboard.summary.writer.event_file_writer import EventFileWriter


def log_scalar(
    writer: "EventFileWriter", step: int, tag: str, value: SupportsFloat
) -> None:
    from tensorboard.compat.proto.event_pb2 import Event  # ty: ignore[missing-module-member]
    from tensorboard.compat.proto.summary_pb2 import Summary  # ty: ignore[missing-module-member]

    writer.add_event(
        Event(
            wall_time=time(),
            step=step,
            summary=Summary(value=[Summary.Value(tag=tag, simple_value=float(value))]),
        )
    )
