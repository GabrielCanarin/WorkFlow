# Runs the Views card's graph: uploads the user's image and returns the drawn view per side.
from pathlib import Path

from ..core.sides import View
from ..core.views import ViewsGraph
from .comfy import ComfyClient
from .files import Cancelled
from .generation import check_cancel, filled, output_file, run_graph
from .jobs import Report


def run_views(  # noqa: PLR0913, PLR0917 - one run's context plus two keyword-only knobs for tests
    client: ComfyClient,
    graph: ViewsGraph,
    image: Path,
    output_root: Path,
    report: Report,
    cancelled: Cancelled,
    *,
    timeout: float = 900.0,
    poll_seconds: float = 1.0,
) -> dict[View, Path]:
    check_cancel(cancelled)
    report(0.0, "Uploading the image")
    nodes = filled(graph.nodes, "LoadImage", "image", client.upload_image(image))
    outputs = run_graph(
        client, nodes, graph.weights, report, cancelled, timeout=timeout, poll_seconds=poll_seconds
    )
    return {
        view: output_file(outputs, node, ("images",), f"{view.label.lower()} view", output_root)
        for view, node in graph.saves.items()
    }
