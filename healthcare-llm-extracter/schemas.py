from pydantic import BaseModel, Field, field_validator
from typing import Optional, List

class PatientInfo(BaseModel):
    name: Optional[str] = Field(description="Patient name")
    age: Optional[int] = Field(description="Patient age")
    gender: Optional[str] = Field(description="Patient gender")
    id: Optional[int] = Field(description="Patient ID or medical record ID")


class MedicalCondition(BaseModel):
    condition: Optional[str] = Field(description="Medical condition or diagnosis")
    severity: Optional[str] = Field(description="Severity level if mentioned")
    date_diagnosed: Optional[str] = Field(description="Date of diagnosis if mentioned")


class Medication(BaseModel):
    name: str = Field(description="Medication name")
    dosage: str = Field(description="Dosage amount")
    frequency: Optional[str] = Field(description="How often to take")
    instructions: Optional[str] = Field(description="Special instructions if mentioned")


class ExtractedMedicalData(BaseModel):
    patient_info: PatientInfo = Field(description="Patient demographic information")
    conditions: List[MedicalCondition] = Field(description="List of Medical conditions")
    medications: List[Medication] = Field(description="List of medications")
    visit_date: Optional[str] = Field(description="Date of visit")
    doctor_name: Optional[str] = Field(description="Attending physician name")
    summary: str = Field(description="Overall summary of the medical record")

