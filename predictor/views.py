from __future__ import annotations

from pathlib import Path
import json

from django.contrib import messages
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.decorators import login_required
from django.contrib.auth.forms import AuthenticationForm
from django.shortcuts import redirect, render

from .forms import PlacementInputForm, RegistrationForm
from .ml import ARTIFACT_DIR, load_artifacts, predict_single

def _artifacts_ready() -> bool:
    return (ARTIFACT_DIR / "best_model.joblib").exists() and (ARTIFACT_DIR / "metadata.json").exists()

def home(request):
    return render(request, "home.html", {"artifacts_ready": _artifacts_ready()})

def register_view(request):
    if request.user.is_authenticated:
        return redirect("dashboard")

    if request.method == "POST":
        form = RegistrationForm(request.POST)
        if form.is_valid():
            form.save()
            messages.success(request, "Registration successful. Please log in.")
            return redirect("login")
    else:
        form = RegistrationForm()
    return render(request, "register.html", {"form": form})

def login_view(request):
    if request.user.is_authenticated:
        return redirect("dashboard")

    if request.method == "POST":
        form = AuthenticationForm(request, data=request.POST)
        if form.is_valid():
            user = form.get_user()
            login(request, user)
            return redirect("dashboard")
    else:
        form = AuthenticationForm()
    return render(request, "login.html", {"form": form})

def logout_view(request):
    logout(request)
    return redirect("login")

@login_required
def dashboard(request):
    form = PlacementInputForm()
    context = {"form": form, "artifacts_ready": _artifacts_ready()}
    if _artifacts_ready():
        _, metadata, _ = load_artifacts()
        context["metadata"] = metadata
    return render(request, "dashboard.html", context)

@login_required
def predict_view(request):
    if request.method != "POST":
        return redirect("dashboard")

    if not _artifacts_ready():
        messages.error(request, "Model artifacts are missing. Run the training script first.")
        return redirect("dashboard")

    form = PlacementInputForm(request.POST)
    if not form.is_valid():
        _, metadata, _ = load_artifacts()
        return render(request, "dashboard.html", {"form": form, "metadata": metadata, "artifacts_ready": True})

    model, metadata, label_encoder = load_artifacts()
    prediction = predict_single(model, label_encoder, form.cleaned_data)

    results = metadata.get("model_results", {})
    comparison = sorted(
        [
            {"name": name.replace("_", " ").title(), "accuracy": details["accuracy"]}
            for name, details in results.items()
        ],
        key=lambda x: x["accuracy"],
        reverse=True,
    )

    return render(
        request,
        "result.html",
        {
            "prediction": prediction,
            "best_model_name": metadata.get("best_model_name", ""),
            "best_accuracy": metadata.get("best_accuracy", 0.0),
            "comparison": comparison,
            "input_data": form.cleaned_data,
        },
    )
