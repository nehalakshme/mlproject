"""
Blood Test Report Analyzer - AI Model
Analyzes blood test reports to identify deficiencies and match diseases
Now includes trained Machine Learning model for improved accuracy
"""

import json
import re
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path
import os


@dataclass
class BloodTestResult:
    """Represents a single blood test parameter"""
    name: str
    value: float
    unit: str
    normal_range: Tuple[float, float]
    is_deficient: bool
    deficiency_type: str  # 'low', 'high', 'normal'


@dataclass
class Deficiency:
    """Represents a detected deficiency"""
    parameter: str
    value: float
    normal_range: Tuple[float, float]
    severity: str  # 'mild', 'moderate', 'severe'
    description: str


@dataclass
class DiseaseMatch:
    """Represents a disease match with confidence score"""
    disease_name: str
    match_percentage: float
    matching_indicators: List[str]
    description: str


class BloodTestAnalyzer:
    """AI Model for analyzing blood test reports"""
    
    def __init__(self, config_path: str = "blood_test_config.json", use_ml: bool = True):
        """Initialize the analyzer with configuration"""
        self.config_path = config_path
        self.config = self._load_config()
        self.normal_ranges = self.config.get("normal_ranges", {})
        self.disease_patterns = self.config.get("disease_patterns", {})
        self.use_ml = use_ml
        self.ml_model = None
        
        # Try to load ML model if requested
        if self.use_ml:
            try:
                import joblib
                model_path = "blood_test_ml_model.pkl"
                if os.path.exists(model_path):
                    self.ml_model = joblib.load(model_path)
                    print("[AI] Machine Learning model loaded successfully")
                else:
                    print("[AI] ML model not found. Using rule-based system. Run train_model.py to train.")
                    self.use_ml = False
            except ImportError:
                print("[AI] joblib not available. Install scikit-learn for ML features.")
                self.use_ml = False
            except Exception as e:
                print(f"[AI] Error loading ML model: {e}. Using rule-based system.")
                self.use_ml = False
        
    def _load_config(self) -> Dict:
        """Load configuration from JSON file"""
        try:
            with open(self.config_path, 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            print(f"Config file not found: {self.config_path}")
            return {}
    
    def parse_blood_test_report(self, report_text: str) -> Dict[str, float]:
        """
        Parse blood test report text and extract parameter values
        Supports both structured and unstructured text formats
        """
        results = {}
        
        # Common blood test parameter patterns
        patterns = {
            'hemoglobin': r'(?:hemoglobin|hb|hgb)[\s:]+([\d.]+)',
            'hematocrit': r'(?:hematocrit|hct|pcv)[\s:]+([\d.]+)',
            'rbc': r'(?:rbc|red blood cells)[\s:]+([\d.]+)',
            'wbc': r'(?:wbc|white blood cells)[\s:]+([\d.]+)',
            'platelets': r'(?:platelets|plt)[\s:]+([\d.]+)',
            'glucose': r'(?:glucose|blood sugar|bs)[\s:]+([\d.]+)',
            'creatinine': r'creatinine[\s:]+([\d.]+)',
            'bun': r'(?:bun|blood urea nitrogen)[\s:]+([\d.]+)',
            'sodium': r'sodium[\s:]+([\d.]+)',
            'potassium': r'potassium[\s:]+([\d.]+)',
            'calcium': r'calcium[\s:]+([\d.]+)',
            'iron': r'iron[\s:]+([\d.]+)',
            'ferritin': r'ferritin[\s:]+([\d.]+)',
            'vitamin_d': r'(?:vitamin d|25-oh vitamin d|vit d)[\s:]+([\d.]+)',
            'vitamin_b12': r'(?:vitamin b12|b12|cobalamin)[\s:]+([\d.]+)',
            'folate': r'(?:folate|folic acid)[\s:]+([\d.]+)',
            'tsh': r'(?:tsh|thyroid stimulating hormone)[\s:]+([\d.]+)',
            't3': r'(?:t3|triiodothyronine)[\s:]+([\d.]+)',
            't4': r'(?:t4|thyroxine)[\s:]+([\d.]+)',
            'alt': r'(?:alt|alanine aminotransferase|sgpt)[\s:]+([\d.]+)',
            'ast': r'(?:ast|aspartate aminotransferase|sgot)[\s:]+([\d.]+)',
            'bilirubin': r'bilirubin[\s:]+([\d.]+)',
            'cholesterol': r'(?:total cholesterol|cholesterol)[\s:]+([\d.]+)',
            'ldl': r'(?:ldl|low density lipoprotein)[\s:]+([\d.]+)',
            'hdl': r'(?:hdl|high density lipoprotein)[\s:]+([\d.]+)',
            'triglycerides': r'triglycerides[\s:]+([\d.]+)',
        }
        
        report_lower = report_text.lower()
        
        for param, pattern in patterns.items():
            match = re.search(pattern, report_lower, re.IGNORECASE)
            if match:
                try:
                    value = float(match.group(1))
                    results[param] = value
                except ValueError:
                    continue
        
        return results
    
    def identify_deficiencies(self, test_results: Dict[str, float]) -> List[Deficiency]:
        """Identify deficiencies in blood test results"""
        deficiencies = []
        
        for param, value in test_results.items():
            if param not in self.normal_ranges:
                continue
                
            normal_range = self.normal_ranges[param]
            min_val = normal_range.get("min", 0)
            max_val = normal_range.get("max", float('inf'))
            unit = normal_range.get("unit", "")
            
            is_low = value < min_val
            is_high = value > max_val
            
            if is_low or is_high:
                # Calculate severity
                if is_low:
                    deviation = (min_val - value) / min_val * 100
                    deficiency_type = "low"
                else:
                    deviation = (value - max_val) / max_val * 100
                    deficiency_type = "high"
                
                if deviation < 10:
                    severity = "mild"
                elif deviation < 25:
                    severity = "moderate"
                else:
                    severity = "severe"
                
                description = f"{param.replace('_', ' ').title()} is {deficiency_type} ({value} {unit}), "
                description += f"normal range: {min_val}-{max_val} {unit}"
                
                deficiencies.append(Deficiency(
                    parameter=param,
                    value=value,
                    normal_range=(min_val, max_val),
                    severity=severity,
                    description=description
                ))
        
        return deficiencies
    
    def match_diseases(self, test_results: Dict[str, float], deficiencies: List[Deficiency]) -> List[DiseaseMatch]:
        """Match diseases based on blood test patterns"""
        disease_matches = []
        
        for disease_name, pattern in self.disease_patterns.items():
            indicators = pattern.get("indicators", {})
            description = pattern.get("description", "")
            
            matching_indicators = []
            match_score = 0.0
            total_weight = 0.0
            
            # Check each indicator
            for indicator_param, indicator_data in indicators.items():
                if indicator_param not in test_results:
                    continue
                
                weight = indicator_data.get("weight", 1.0)
                condition = indicator_data.get("condition", "low")
                threshold = indicator_data.get("threshold", 0)
                
                value = test_results[indicator_param]
                matches = False
                
                if condition == "low" and value < threshold:
                    matches = True
                elif condition == "high" and value > threshold:
                    matches = True
                elif condition == "range":
                    min_thresh = indicator_data.get("min", 0)
                    max_thresh = indicator_data.get("max", float('inf'))
                    matches = min_thresh <= value <= max_thresh
                
                if matches:
                    matching_indicators.append(
                        f"{indicator_param.replace('_', ' ').title()}: {value} "
                        f"({condition} threshold: {threshold})"
                    )
                    match_score += weight
                
                total_weight += weight
            
            if total_weight > 0:
                match_percentage = (match_score / total_weight) * 100
                
                if match_percentage > 0:
                    disease_matches.append(DiseaseMatch(
                        disease_name=disease_name,
                        match_percentage=round(match_percentage, 2),
                        matching_indicators=matching_indicators,
                        description=description
                    ))
        
        # Sort by match percentage (descending)
        disease_matches.sort(key=lambda x: x.match_percentage, reverse=True)
        
        return disease_matches
    
    def analyze_report(self, report_text: str) -> Dict:
        """
        Main analysis function that processes a blood test report
        Returns deficiencies and disease matches
        Uses ML model if available, otherwise falls back to rule-based system
        """
        # Parse the report
        test_results = self.parse_blood_test_report(report_text)
        
        if not test_results:
            return {
                "error": "No blood test parameters found in the report",
                "test_results": {},
                "deficiencies": [],
                "disease_matches": [],
                "model_type": "none"
            }
        
        # Use ML model if available
        if self.use_ml and self.ml_model:
            return self._analyze_with_ml(test_results)
        else:
            return self._analyze_with_rules(test_results)
    
    def _analyze_with_ml(self, test_results: Dict[str, float]) -> Dict:
        """Analyze using trained ML model"""
        try:
            import numpy as np
            
            ml_data = self.ml_model
            deficiency_model = ml_data['deficiency_model']
            disease_model = ml_data['disease_model']
            scaler = ml_data['scaler']
            feature_names = ml_data['feature_names']
            disease_names = ml_data['disease_names']
            
            # Create feature vector
            feature_vector = np.array([
                [test_results.get(param, 0) for param in feature_names]
            ])
            
            # Scale features
            feature_vector_scaled = scaler.transform(feature_vector)
            
            # Predict deficiency
            deficiency_prob = deficiency_model.predict_proba(feature_vector_scaled)[0]
            has_deficiency = deficiency_model.predict(feature_vector_scaled)[0]
            
            # Get rule-based deficiencies for details
            deficiencies = self.identify_deficiencies(test_results)
            
            # Predict diseases with ML
            disease_probs = disease_model.predict_proba(feature_vector_scaled)
            disease_predictions = disease_model.predict(feature_vector_scaled)[0]
            
            # Combine ML predictions with rule-based for better results
            rule_based_matches = self.match_diseases(test_results, deficiencies)
            rule_based_dict = {dm.disease_name: dm for dm in rule_based_matches}
            
            # Create disease matches combining ML and rules
            disease_matches = []
            for idx, disease_name in enumerate(disease_names):
                ml_predicted = disease_predictions[idx] == 1
                ml_confidence = np.mean([prob[1] for prob in disease_probs[idx]]) * 100 if ml_predicted else 0
                
                # Get rule-based match if exists
                rule_match = rule_based_dict.get(disease_name)
                rule_percentage = rule_match.match_percentage if rule_match else 0
                
                # Combine ML and rule-based (weighted average)
                if ml_predicted or rule_percentage > 0:
                    # ML gets 60% weight, rules get 40%
                    combined_percentage = (ml_confidence * 0.6 + rule_percentage * 0.4) if ml_predicted else rule_percentage
                    
                    disease_info = self.disease_patterns.get(disease_name, {})
                    disease_matches.append({
                        "disease_name": disease_name,
                        "match_percentage": round(combined_percentage, 2),
                        "ml_predicted": ml_predicted,
                        "ml_confidence": round(ml_confidence, 2),
                        "rule_based_match": round(rule_percentage, 2),
                        "matching_indicators": rule_match.matching_indicators if rule_match else [],
                        "description": disease_info.get("description", "")
                    })
            
            # Sort by match percentage
            disease_matches.sort(key=lambda x: x['match_percentage'], reverse=True)
            
            return {
                "test_results": test_results,
                "deficiencies": [
                    {
                        "parameter": d.parameter,
                        "value": d.value,
                        "normal_range": d.normal_range,
                        "severity": d.severity,
                        "description": d.description,
                        "ml_confidence": round(deficiency_prob[1] * 100, 2) if has_deficiency else 0
                    }
                    for d in deficiencies
                ],
                "disease_matches": disease_matches,
                "model_type": "ml",
                "ml_deficiency_confidence": round(deficiency_prob[1] * 100, 2)
            }
        except Exception as e:
            print(f"[AI] ML prediction error: {e}. Falling back to rule-based.")
            return self._analyze_with_rules(test_results)
    
    def _analyze_with_rules(self, test_results: Dict[str, float]) -> Dict:
        """Analyze using rule-based system"""
        # Identify deficiencies
        deficiencies = self.identify_deficiencies(test_results)
        
        # Match diseases
        disease_matches = self.match_diseases(test_results, deficiencies)
        
        return {
            "test_results": test_results,
            "deficiencies": [
                {
                    "parameter": d.parameter,
                    "value": d.value,
                    "normal_range": d.normal_range,
                    "severity": d.severity,
                    "description": d.description
                }
                for d in deficiencies
            ],
            "disease_matches": [
                {
                    "disease_name": dm.disease_name,
                    "match_percentage": dm.match_percentage,
                    "matching_indicators": dm.matching_indicators,
                    "description": dm.description
                }
                for dm in disease_matches
            ],
            "model_type": "rule-based"
        }
    
    def print_analysis(self, analysis_result: Dict):
        """Pretty print the analysis results"""
        print("\n" + "="*80)
        print("BLOOD TEST REPORT ANALYSIS")
        print("="*80)
        
        print("\n[DETECTED PARAMETERS]")
        print("-" * 80)
        for param, value in analysis_result.get("test_results", {}).items():
            print(f"  - {param.replace('_', ' ').title()}: {value}")
        
        deficiencies = analysis_result.get("deficiencies", [])
        if deficiencies:
            print("\n[!] DEFICIENCIES DETECTED:")
            print("-" * 80)
            for i, defi in enumerate(deficiencies, 1):
                print(f"\n  {i}. {defi['parameter'].replace('_', ' ').title()}")
                print(f"     Value: {defi['value']}")
                print(f"     Normal Range: {defi['normal_range'][0]}-{defi['normal_range'][1]}")
                print(f"     Severity: {defi['severity'].upper()}")
                print(f"     {defi['description']}")
        else:
            print("\n[OK] NO DEFICIENCIES DETECTED")
            print("-" * 80)
            print("  All parameters are within normal ranges.")
        
        disease_matches = analysis_result.get("disease_matches", [])
        if disease_matches:
            print("\n[DISEASE MATCHES]")
            print("-" * 80)
            for i, match in enumerate(disease_matches, 1):
                print(f"\n  {i}. {match['disease_name'].upper()}")
                print(f"     Match: {match['match_percentage']:.1f}%")
                print(f"     Description: {match['description']}")
                if match['matching_indicators']:
                    print(f"     Matching Indicators:")
                    for indicator in match['matching_indicators']:
                        print(f"       - {indicator}")
        else:
            print("\n[OK] NO DISEASE MATCHES FOUND")
            print("-" * 80)
            print("  No significant disease patterns detected.")
        
        print("\n" + "="*80 + "\n")


if __name__ == "__main__":
    # Example usage
    analyzer = BloodTestAnalyzer()
    
    # Sample blood test report
    sample_report = """
    Blood Test Report
    Date: 2024-01-15
    
    Hemoglobin: 10.5 g/dL
    Hematocrit: 32%
    RBC: 3.8 million/μL
    WBC: 4.2 thousand/μL
    Platelets: 150 thousand/μL
    Iron: 35 μg/dL
    Ferritin: 8 ng/mL
    Vitamin D: 18 ng/mL
    Vitamin B12: 180 pg/mL
    Folate: 4.5 ng/mL
    Glucose: 95 mg/dL
    Creatinine: 0.9 mg/dL
    """
    
    result = analyzer.analyze_report(sample_report)
    analyzer.print_analysis(result)

