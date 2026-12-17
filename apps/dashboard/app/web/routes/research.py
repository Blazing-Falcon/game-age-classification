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
    "explainability": "/research/explainability",
    "holdout": "/research/holdout",
}


@router.get("/research/local-figures/{name}")
def figure(name: str) -> FileResponse:
    asset = local_figure(name)
    if asset is None:
        raise HTTPException(404)
    return FileResponse(asset.file, media_type="image/png")


@router.get("/research", response_class=HTMLResponse)
@router.get("/research/{section}", response_class=HTMLResponse)
def page(request: Request) -> HTMLResponse:
    section = request.path_params.get("section", "overview")
    if section not in SECTIONS or (section == "overview" and request.path_params):
        raise HTTPException(404)
    study: Research = request.app.state.research
    params = request.query_params
    selected = {}
    if section == "transfer":
        matrices = study.charts.cv_matrices
        model = params.get("matrix", FINAL)
        selected["matrix"] = next((item for item in matrices if item.model == model), matrices[0])
    elif section == "cnn":
        matrices = study.cnn_charts.matrices
        selected["matrix"] = next(
            (item for item in matrices if item.model == params.get("matrix")), matrices[0]
        )
    elif section == "classical":
        charts = study.classical_charts
        selected["matrix"] = next(
            (
                item
                for item in charts.matrices
                if f"{item.model}-{item.strategy}" == params.get("matrix")
            ),
            charts.matrices[0],
        )
        selected["arm"] = next(
            (item for item in charts.arm_matrices if item.strategy == params.get("arm_matrix")),
            charts.arm_matrices[0],
        )
    elif section == "holdout":
        model = params.get("model", FINAL)
        if model not in study.holdout:
            model = FINAL
        arm = params.get("arm", "none")
        if arm not in study.holdout[model]:
            arm = "none"
        selected["matrix"] = next(
            item
            for item in study.holdout_charts.matrices
            if item.model == model and item.strategy == arm
        )
    return render(
        request,
        f"research/{section}.html",
        active="research",
        section=section,
        sections=SECTIONS,
        study=study,
        groups=AGE_GROUPS,
        final=study.cv[FINAL],
        selected=selected,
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
