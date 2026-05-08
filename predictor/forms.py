from django import forms
from django.contrib.auth.forms import UserCreationForm
from django.contrib.auth.models import User

BRANCH_CHOICES = [
    ("CSE", "CSE"),
    ("ECE", "ECE"),
    ("ME", "ME"),
    ("CE", "CE"),
    ("EE", "EE"),
    ("IT", "IT"),
    ("Chemical", "Chemical"),
    ("Other", "Other"),
]

TIER_CHOICES = [
    ("Tier-1", "Tier-1"),
    ("Tier-2", "Tier-2"),
    ("Tier-3", "Tier-3"),
]

class RegistrationForm(UserCreationForm):
    email = forms.EmailField(required=True)

    class Meta:
        model = User
        fields = ("username", "email", "password1", "password2")

    def save(self, commit=True):
        user = super().save(commit=False)
        user.email = self.cleaned_data["email"]
        if commit:
            user.save()
        return user

class PlacementInputForm(forms.Form):
    branch = forms.ChoiceField(choices=BRANCH_CHOICES, widget=forms.Select(attrs={"class": "form-select"}))
    college_tier = forms.ChoiceField(choices=TIER_CHOICES, widget=forms.Select(attrs={"class": "form-select"}))
    cgpa = forms.FloatField(min_value=0, max_value=10, widget=forms.NumberInput(attrs={"class": "form-control", "step": "0.01"}))
    backlogs = forms.IntegerField(min_value=0, initial=0, widget=forms.NumberInput(attrs={"class": "form-control"}))
    coding_skills = forms.IntegerField(min_value=0, max_value=10, widget=forms.NumberInput(attrs={"class": "form-control"}))
    dsa_score = forms.IntegerField(min_value=0, max_value=10, widget=forms.NumberInput(attrs={"class": "form-control"}))
    ml_knowledge = forms.IntegerField(min_value=0, max_value=10, widget=forms.NumberInput(attrs={"class": "form-control"}))
    system_design = forms.IntegerField(min_value=0, max_value=10, widget=forms.NumberInput(attrs={"class": "form-control"}))
    aptitude_score = forms.FloatField(min_value=0, max_value=100, widget=forms.NumberInput(attrs={"class": "form-control", "step": "0.01"}))
    communication_skills = forms.IntegerField(min_value=0, max_value=10, widget=forms.NumberInput(attrs={"class": "form-control"}))
    internships = forms.IntegerField(min_value=0, max_value=3, widget=forms.NumberInput(attrs={"class": "form-control"}))
    projects_count = forms.IntegerField(min_value=0, max_value=5, widget=forms.NumberInput(attrs={"class": "form-control"}))
    certifications = forms.IntegerField(min_value=0, max_value=4, widget=forms.NumberInput(attrs={"class": "form-control"}))
    hackathons = forms.IntegerField(min_value=0, max_value=3, widget=forms.NumberInput(attrs={"class": "form-control"}))
    open_source_contributions = forms.IntegerField(min_value=0, max_value=2, widget=forms.NumberInput(attrs={"class": "form-control"}))
    extracurricular_activities = forms.IntegerField(min_value=0, max_value=3, widget=forms.NumberInput(attrs={"class": "form-control"}))
