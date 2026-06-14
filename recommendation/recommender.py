"""
Recommendation Engine for PlantGPT
Provides disease recommendations based on predictions
"""

import json
from pathlib import Path
from typing import Dict, List, Optional
from loguru import logger


class DiseaseDatabase:
    """
    Disease database with symptoms, prevention, and treatment information
    """
    
    DISEASE_DATA = {
        "Apple___Apple_scab": {
            "disease_name": "Apple Scab",
            "symptoms": [
                "Olive-green spots with velvety texture on leaves",
                "Circular lesions with concentric rings",
                "Premature leaf drop",
                "Fruit spots with rough brown appearance"
            ],
            "prevention": [
                "Select resistant apple varieties",
                "Prune to improve air circulation",
                "Remove fallen leaves in autumn",
                "Apply lime-sulfur or other fungicides in spring",
                "Maintain proper tree spacing"
            ],
            "treatment": {
                "chemical": [
                    "Captan fungicide",
                    "Sulfur-based fungicides",
                    "Sterol inhibitors (triazoles)",
                    "Strobilurins"
                ],
                "organic": [
                    "Lime-sulfur spray",
                    "Sulfur dust",
                    "Neem oil",
                    "Copper-based fungicides"
                ]
            },
            "severity": "Medium"
        },
        "Apple___Black_rot": {
            "disease_name": "Apple Black Rot",
            "symptoms": [
                "Circular black spots on leaves",
                "Dark lesions on fruit with concentric rings",
                "Cankers on branches",
                "Fruit may drop prematurely"
            ],
            "prevention": [
                "Remove infected branches and twigs",
                "Improve air circulation",
                "Avoid overhead watering",
                "Clean pruning tools between cuts",
                "Plant in well-drained soil"
            ],
            "treatment": {
                "chemical": [
                    "Copper fungicides",
                    "Captan",
                    "Sulfur-based products"
                ],
                "organic": [
                    "Copper sulfate",
                    "Lime-sulfur",
                    "Neem oil"
                ]
            },
            "severity": "High"
        },
        "Tomato___Early_blight": {
            "disease_name": "Early Blight",
            "symptoms": [
                "Brown circular spots with concentric rings on lower leaves",
                "Yellow halo around lesions",
                "Spots enlarge and coalescence",
                "Lower leaf defoliation"
            ],
            "prevention": [
                "Remove lower leaves when plants are 8-10 inches tall",
                "Mulch soil around plants",
                "Avoid overhead watering",
                "Improve air circulation",
                "Rotate crops for 3 years"
            ],
            "treatment": {
                "chemical": [
                    "Chlorothalonil",
                    "Mancozeb",
                    "Copper-based fungicides"
                ],
                "organic": [
                    "Copper fungicide",
                    "Sulfur",
                    "Bacillus subtilis"
                ]
            },
            "severity": "Medium"
        },
        "Tomato___Late_blight": {
            "disease_name": "Late Blight",
            "symptoms": [
                "Water-soaked spots on leaves",
                "White sporulation on leaf undersides",
                "Rapid leaf defoliation",
                "Brown rot on fruit",
                "Mushy stems"
            ],
            "prevention": [
                "Use disease-resistant varieties",
                "Avoid overhead watering",
                "Remove infected plants immediately",
                "Improve air circulation",
                "Plant in well-draining soil"
            ],
            "treatment": {
                "chemical": [
                    "Metalaxyl",
                    "Copper fungicides",
                    "Chlorothalonil"
                ],
                "organic": [
                    "Copper-based fungicides",
                    "Bacillus subtilis",
                    "Sulfur"
                ]
            },
            "severity": "Very High"
        },
        "Tomato___Healthy": {
            "disease_name": "Healthy Tomato",
            "symptoms": [
                "No visible disease symptoms",
                "Vibrant green foliage",
                "Healthy fruit development"
            ],
            "prevention": [
                "Continue regular maintenance",
                "Monitor for early signs of disease",
                "Maintain proper watering schedule",
                "Provide adequate nutrients"
            ],
            "treatment": {
                "chemical": [],
                "organic": []
            },
            "severity": "None"
        },
        "Potato___Late_blight": {
            "disease_name": "Potato Late Blight",
            "symptoms": [
                "Water-soaked spots on leaves and stems",
                "Brownish lesions with fuzzy white growth",
                "Rapid plant wilting and death",
                "Soft rot on potato tubers"
            ],
            "prevention": [
                "Use certified disease-free seed potatoes",
                "Plant resistant varieties",
                "Avoid overhead irrigation",
                "Maintain adequate spacing",
                "Remove cull piles away from fields"
            ],
            "treatment": {
                "chemical": [
                    "Mancozeb",
                    "Chlorothalonil",
                    "Metalaxyl + mancozeb"
                ],
                "organic": [
                    "Copper fungicides",
                    "Bacillus subtilis"
                ]
            },
            "severity": "Very High"
        },
        "Pepper,_bell___Bacterial_spot": {
            "disease_name": "Bacterial Spot",
            "symptoms": [
                "Small, dark, oily-looking spots on leaves",
                "Spots with yellow halo",
                "Spots on fruit are raised and scabby",
                "Fruit becomes unmarketable"
            ],
            "prevention": [
                "Use certified disease-free seeds",
                "Avoid overhead watering",
                "Remove infected plants",
                "Rotate crops for 3-4 years",
                "Use copper-based bactericides preventatively"
            ],
            "treatment": {
                "chemical": [
                    "Copper fungicides",
                    "Streptomycin sulfate"
                ],
                "organic": [
                    "Copper-based fungicides",
                    "Bacillus subtilis"
                ]
            },
            "severity": "Medium"
        },
    }
    
    @classmethod
    def get_disease_info(cls, disease_name: str) -> Dict:
        """
        Get information for a disease
        
        Args:
            disease_name: Name of the disease
            
        Returns:
            Dictionary with disease information
        """
        return cls.DISEASE_DATA.get(disease_name, cls.get_default_disease_info())
    
    @staticmethod
    def get_default_disease_info() -> Dict:
        """Get default disease information template"""
        return {
            "disease_name": "Unknown Disease",
            "symptoms": ["Unknown symptoms - Please consult an expert"],
            "prevention": ["Monitor plant health regularly"],
            "treatment": {
                "chemical": ["Consult local agricultural extension"],
                "organic": ["Consult local agricultural extension"]
            },
            "severity": "Unknown"
        }


class Recommender:
    """
    Recommendation engine for disease management
    """
    
    def __init__(self, database_file: Optional[str] = None):
        """
        Initialize recommender
        
        Args:
            database_file: Optional path to JSON database file
        """
        self.db = DiseaseDatabase()
        
        if database_file and Path(database_file).exists():
            self.load_custom_database(database_file)
    
    def load_custom_database(self, database_file: str):
        """
        Load custom disease database from JSON
        
        Args:
            database_file: Path to JSON file
        """
        try:
            with open(database_file, 'r') as f:
                self.db.DISEASE_DATA = json.load(f)
            logger.info(f"Loaded custom database from {database_file}")
        except Exception as e:
            logger.error(f"Failed to load database: {e}")
    
    def get_recommendation(
        self,
        plant: str,
        disease: str,
        confidence: float = 1.0
    ) -> Dict:
        """
        Get recommendation for a plant-disease prediction
        
        Args:
            plant: Plant name
            disease: Disease name
            confidence: Confidence score (0-1)
            
        Returns:
            Recommendation dictionary
        """
        disease_key = f"{plant}___{disease}"
        disease_info = self.db.get_disease_info(disease_key)
        
        recommendation = {
            "plant": plant,
            "disease": disease,
            "disease_name": disease_info["disease_name"],
            "confidence": float(confidence),
            "severity": disease_info["severity"],
            "symptoms": disease_info["symptoms"],
            "prevention_measures": disease_info["prevention"],
            "treatment": disease_info["treatment"],
            "urgency": self._calculate_urgency(disease_info["severity"], confidence)
        }
        
        # Add additional recommendations based on severity
        if disease_info["severity"] in ["Very High", "High"]:
            recommendation["urgent_action"] = "Immediate intervention required"
        elif disease_info["severity"] == "Medium":
            recommendation["urgent_action"] = "Monitor closely and treat if necessary"
        else:
            recommendation["urgent_action"] = "No immediate action needed"
        
        return recommendation
    
    @staticmethod
    def _calculate_urgency(severity: str, confidence: float) -> str:
        """Calculate urgency level"""
        severity_score = {
            "Very High": 5,
            "High": 4,
            "Medium": 3,
            "Low": 2,
            "None": 1
        }.get(severity, 0)
        
        combined_score = severity_score * confidence
        
        if combined_score >= 4:
            return "Critical"
        elif combined_score >= 2.5:
            return "High"
        elif combined_score >= 1.5:
            return "Medium"
        else:
            return "Low"
    
    def get_batch_recommendations(
        self,
        predictions: List[Dict]
    ) -> List[Dict]:
        """
        Get recommendations for multiple predictions
        
        Args:
            predictions: List of prediction dictionaries with plant, disease, confidence
            
        Returns:
            List of recommendations
        """
        recommendations = []
        for pred in predictions:
            rec = self.get_recommendation(
                plant=pred['plant'],
                disease=pred['disease'],
                confidence=pred.get('confidence', 1.0)
            )
            recommendations.append(rec)
        
        return recommendations
    
    def format_recommendation_text(self, recommendation: Dict) -> str:
        """
        Format recommendation as readable text
        
        Args:
            recommendation: Recommendation dictionary
            
        Returns:
            Formatted text
        """
        text = f"""
=== DISEASE RECOMMENDATION ===

Plant: {recommendation['plant']}
Disease: {recommendation['disease_name']}
Confidence: {recommendation['confidence']:.1%}
Severity: {recommendation['severity']}
Urgency: {recommendation['urgency']}

{recommendation['urgent_action']}

SYMPTOMS:
{self._format_list(recommendation['symptoms'])}

PREVENTION MEASURES:
{self._format_list(recommendation['prevention_measures'])}

CHEMICAL TREATMENT:
{self._format_list(recommendation['treatment']['chemical'])}

ORGANIC TREATMENT:
{self._format_list(recommendation['treatment']['organic'])}

==============================
        """
        return text
    
    @staticmethod
    def _format_list(items: List[str], indent: int = 2) -> str:
        """Format list as bullet points"""
        prefix = " " * indent + "• "
        return "\n".join([prefix + item for item in items])


def save_recommendations(recommendations: List[Dict], output_file: str):
    """
    Save recommendations to JSON file
    
        Args:
        recommendations: List of recommendations
        output_file: Path to save JSON file
    """
    with open(output_file, 'w') as f:
        json.dump(recommendations, f, indent=2)
    logger.info(f"Recommendations saved to {output_file}")


def create_disease_database_json(output_file: str):
    """
    Create disease database JSON file
    
    Args:
        output_file: Path to save JSON file
    """
    with open(output_file, 'w') as f:
        json.dump(DiseaseDatabase.DISEASE_DATA, f, indent=2)
    logger.info(f"Disease database saved to {output_file}")


# Example usage
if __name__ == "__main__":
    # Create recommender
    recommender = Recommender()
    
    # Example prediction
    prediction = {
        'plant': 'Tomato',
        'disease': 'Early_blight',
        'confidence': 0.95
    }
    
    # Get recommendation
    rec = recommender.get_recommendation(**prediction)
    
    # Print formatted recommendation
    print(recommender.format_recommendation_text(rec))
    
    # Save database
    output_dir = Path('recommendation')
    output_dir.mkdir(exist_ok=True)
    create_disease_database_json(str(output_dir / 'disease_database.json'))
