"""
Simple test script for the Blood Test Analyzer
"""

from blood_test_analyzer import BloodTestAnalyzer

def main():
    print("="*80)
    print("BLOOD TEST ANALYZER - AI MODEL")
    print("="*80)
    print("\nThis AI model analyzes blood test reports to:")
    print("1. Identify deficiencies (low/high values)")
    print("2. Match diseases with percentage confidence")
    print("\n" + "="*80 + "\n")
    
    # Initialize analyzer
    analyzer = BloodTestAnalyzer()
    
    # Get user input
    print("Enter your blood test report (or press Enter for sample):")
    print("(You can paste multiple lines, type 'END' on a new line when done)")
    
    lines = []
    while True:
        line = input()
        if line.strip().upper() == 'END':
            break
        if not line.strip() and not lines:
            # Use sample if empty
            break
        lines.append(line)
    
    if not lines:
        # Use sample report
        report = """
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
        print("\nUsing sample report...\n")
    else:
        report = "\n".join(lines)
    
    # Analyze
    result = analyzer.analyze_report(report)
    
    # Display results
    analyzer.print_analysis(result)
    
    # Summary
    print("\nSUMMARY:")
    print(f"  - Parameters analyzed: {len(result.get('test_results', {}))}")
    print(f"  - Deficiencies found: {len(result.get('deficiencies', []))}")
    print(f"  - Disease matches: {len(result.get('disease_matches', []))}")
    
    if result.get('disease_matches'):
        print("\nTop 3 Disease Matches:")
        for i, match in enumerate(result['disease_matches'][:3], 1):
            print(f"  {i}. {match['disease_name']}: {match['match_percentage']:.1f}%")

if __name__ == "__main__":
    main()

