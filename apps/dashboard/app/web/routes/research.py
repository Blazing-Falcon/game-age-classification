"""Research pages and allow-listed figure downloads."""

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse

from app.core.labels import AGE_GROUPS
from app.core.research import BASELINE, CLASSICAL, CNN, FINAL
from app.services.research import LOCAL_FIGURES, Research, local_figure
from app.web.deps import render

router = APIRouter()
SECTIONS = {
    "overview": "/research",
    "dataset": "/research/dataset",
    "classical": "/research/classical",
    "cnn": "/research/cnn",
    "transfer": "/research/transfer",
    "holdout": "/research/holdout",
}


@router.get("/research/{path:path}.png")
def figure(request: Request, path: str) -> FileResponse:
    study: Research = request.app.state.research
    name = f"{path}.png"
    if name.startswith("local-figures/"):
        asset = local_figure(name.removeprefix("local-figures/"))
    else:
        asset = study.figures.get(name)
    if asset is None or not asset.file.is_file():
        raise HTTPException(404)
    return FileResponse(asset.file, media_type="image/png")


@router.get("/research", response_class=HTMLResponse)
@router.get("/research/{section}", response_class=HTMLResponse)
def page(request: Request) -> HTMLResponse:
    section = request.path_params.get("section", "overview")
    if section not in SECTIONS or (section == "overview" and request.path_params):
        raise HTTPException(404)
    study: Research = request.app.state.research
    return render(
        request,
        f"research/{section}.html",
        active="research",
        section=section,
        sections=SECTIONS,
        study=study,
        groups=AGE_GROUPS,
        final=study.cv[FINAL],
        baseline=study.cv[BASELINE],
        classical=[study.cv[model] for model in CLASSICAL],
        cnn=[study.cv[model] for model in CNN],
        holdout_final=study.holdout[FINAL]["none"],
        local_figures={
            name.removesuffix(".png"): asset
            for name in LOCAL_FIGURES
            if section == "classical" and (asset := local_figure(name)) is not None
        },
    )
