from pydantic import BaseModel


class ProbabilityResponse(BaseModel):
    abnormal: float
    normal: float


class PredictionResponse(BaseModel):
    filename: str
    prediction: str
    confidence: float
    probabilities: ProbabilityResponse
    message: str


class AnalysisResponse(BaseModel):
    filename: str
    prediction: str
    confidence: float
    probabilities: ProbabilityResponse
    heatmap_url: str
    report_url: str
    message: str