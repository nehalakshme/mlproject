"""
Example usage of the Blood Test Analyzer
"""

from blood_test_analyzer import BloodTestAnalyzer
import json


def example_1_basic_usage():
    """Basic usage example"""
    print("\n" + "="*80)
    print("EXAMPLE 1: Basic Usage")
    print("="*80)
    
    analyzer = BloodTestAnalyzer()
    
    # Sample blood test report
    report = """
    Blood Test Report - Patient: John Doe
    Date: 2024-01-15
    
    Complete Blood Count (CBC):
    Hemoglobin: 10.5 g/dL
    Hematocrit: 32%
    RBC: 3.8 million/μL
    WBC: 5.2 thousand/μL
    Platelets: 180 thousand/μL
    
    Iron Studies:
    Iron: 35 μg/dL
    Ferritin: 8 ng/mL
    
    Vitamins:
    Vitamin D: 18 ng/mL
    Vitamin B12: 250 pg/mL
    Folate: 4.2 ng/mL
    
    Metabolic Panel:
    Glucose: 95 mg/dL
    Creatinine: 0.9 mg/dL
    """
    
    result = analyzer.analyze_report(report)
    analyzer.print_analysis(result)


def example_2_json_output():
    """Example with JSON output"""
    print("\n" + "="*80)
    print("EXAMPLE 2: JSON Output")
    print("="*80)
    
    analyzer = BloodTestAnalyzer()
    
    report = """
    Blood Test Results:
    Hemoglobin: 11.2 g/dL
    Iron: 45 μg/dL
    Ferritin: 12 ng/mL
    Vitamin D: 22 ng/mL
    TSH: 5.2 mIU/L
    T4: 4.2 μg/dL
    """
    
    result = analyzer.analyze_report(report)
    
    # Convert to JSON
    json_output = json.dumps(result, indent=2)
    print(json_output)


def example_3_custom_analysis():
    """Example with custom analysis"""
    print("\n" + "="*80)
    print("EXAMPLE 3: Custom Analysis")
    print("="*80)
    
    analyzer = BloodTestAnalyzer()
    
    report = """
    Lab Results:
    Glucose: 125 mg/dL
    Cholesterol: 245 mg/dL
    LDL: 165 mg/dL
    HDL: 35 mg/dL
    Triglycerides: 180 mg/dL
    """
    
    result = analyzer.analyze_report(report)
    
    # Custom processing
    print("\nSummary:")
    print(f"Total parameters analyzed: {len(result['test_results'])}")
    print(f"Deficiencies found: {len(result['deficiencies'])}")
    print(f"Disease matches found: {len(result['disease_matches'])}")
    
    if result['disease_matches']:
        print("\nTop disease match:")
        top_match = result['disease_matches'][0]
        print(f"  Disease: {top_match['disease_name']}")
        print(f"  Confidence: {top_match['match_percentage']:.1f}%")


def example_4_file_input():
    """Example reading from a file"""
    print("\n" + "="*80)
    print("EXAMPLE 4: File Input")
    print("="*80)
    
    # Create a sample report file
    sample_report_content = """
    Blood Test Report
    Patient ID: 12345
    Date: 2024-01-20
    
    Hemoglobin: 9.8 g/dL
    Hematocrit: 30%
    RBC: 3.5 million/μL
    WBC: 3.8 thousand/μL
    Platelets: 120 thousand/μL
    Iron: 28 μg/dL
    Ferritin: 6 ng/mL
    Vitamin B12: 150 pg/mL
    Folate: 3.8 ng/mL
    """
    
    # Write sample file
    with open("sample_report.txt", "w") as f:
        f.write(sample_report_content)
    
    # Read and analyze
    analyzer = BloodTestAnalyzer()
    with open("sample_report.txt", "r") as f:
        report_text = f.read()
    
    result = analyzer.analyze_report(report_text)
    analyzer.print_analysis(result)


if __name__ == "__main__":
    # Run all examples
    example_1_basic_usage()
    example_2_json_output()
    example_3_custom_analysis()
    example_4_file_input()




