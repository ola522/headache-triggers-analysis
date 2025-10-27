from django import forms
from django.utils import timezone
from django.utils.timezone import now
from django.contrib.auth.models import User

class HeadacheForm(forms.Form):
    date       = forms.DateField(widget=forms.DateInput(attrs={"type": "date"}), initial=timezone.localdate)
    start_hour = forms.IntegerField(min_value=0, max_value=23)
    end_hour   = forms.IntegerField(min_value=0, max_value=23)
    latitude   = forms.DecimalField(max_digits=8, decimal_places=4,
                                    widget=forms.HiddenInput)
    longitude  = forms.DecimalField(max_digits=9, decimal_places=4,
                                    widget=forms.HiddenInput)

    city       = forms.CharField(max_length=128, required=False,
                                 widget=forms.HiddenInput)


    def clean(self):
        cd = super().clean()
        if cd.get("start_hour") is not None and cd.get("end_hour") is not None \
           and cd["start_hour"] > cd["end_hour"]:
            raise forms.ValidationError("Godzina początku nie może być późniejsza niż godzina końca.")
        return cd
    


class RegisterForm(forms.ModelForm):
    password = forms.CharField(widget=forms.PasswordInput)

    class Meta:
        model  = User
        fields = ("username", "email", "password")

    def clean_email(self):
        email = self.cleaned_data["email"].lower()
        if User.objects.filter(email=email).exists():
            raise forms.ValidationError("Ten e-mail jest już używany.")
        return email

    def save(self, commit=True):
        user = super().save(commit=False)
        user.set_password(self.cleaned_data["password"])
        user.email = user.email.lower()
        if commit:
            user.save()
        return user