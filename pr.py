import tkinter as tk
from tkinter import ttk, messagebox, simpledialog, filedialog
import random
from datetime import datetime
import math
import json
import os
from PIL import Image, ImageTk, ImageOps
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import cv2
import pytesseract
from pdf2image import convert_from_path
import threading
import time

class MedisonAI:
    def __init__(self, root):
        self.root = root
        self.root.title(" MEDISON AI - Healthcare Assistant")
        self.root.geometry("1000x800")
        self.root.configure(bg="#FAF06B")
        self.root.minsize(1000, 1250)
        
        # Initialize user data
        self.current_user = None
        self.user_data = {}
        self.history_file = "medison_ai_history.json"
        
        # Load existing user data if available
        self.load_user_data()
        
        # Load skin disease model (placeholder - in real implementation, load a trained model)
        self.skin_model = None
        self.skin_classes = [
            "Acne", "Eczema", "Psoriasis", "Ringworm", "Rosacea", 
            "Melanoma", "Basal Cell Carcinoma", "Warts", "Hives", "Vitiligo"
        ]
        
        # Initialize camera variables
        self.camera = None
        self.is_camera_active = False
        self.current_frame = None
        self.capture_image = None
        
        # Style configuration
        self.style = ttk.Style()
        self.style.theme_use('clam')
        
        # Configure styles
        self.style.configure('Title.TLabel', 
                            font=('Arial', 18, 'bold'), 
                            background="#083e62", 
                            foreground='white')
        
        self.style.configure('Subtitle.TLabel', 
                            font=('Arial', 11, 'bold'), 
                            background='#e8f4f8', 
                            foreground="#0365a6")
        
        self.style.configure('Card.TFrame', 
                            background='white', 
                            relief=tk.RAISED, 
                            borderwidth=1)
        
        self.style.configure('Custom.Treeview', 
                            background='white', 
                            fieldbackground='white', 
                            foreground='black',
                            rowheight=25)
        
        self.style.configure('Custom.Treeview.Heading', 
                            font=('Arial', 9, 'bold'), 
                            background="#e91111", 
                            foreground='white')
        
        self.style.configure('Action.TButton', 
                            font=('Arial', 9, 'bold'), 
                            background="#e1662c", 
                            foreground='white',
                            padding=(8, 4))
        
        self.style.map('Action.TButton', 
                      background=[('active', '#1c5a88')])
        
        # Expanded dataset of symptoms and diseases 
        self.disease_data = {
            "Common Cold": {"symptoms": ["cough", "sore throat", "runny nose", "sneezing", "congestion", "mild headache", "mild fatigue"], "severity": "Low"},
            "Influenza": {"symptoms": ["fever", "headache", "cough", "fatigue", "body aches", "chills", "sweating", "nasal congestion"], "severity": "Medium"},
            "Malaria": {"symptoms": ["fever", "chills", "sweating", "headache", "nausea", "vomiting", "diarrhea", "abdominal pain", "muscle pain"], "severity": "High"},
            "Dengue": {"symptoms": ["fever", "rash", "headache", "joint pain", "vomiting", "muscle pain", "swollen glands", "eye pain"], "severity": "High"},
            "Allergy": {"symptoms": ["sneezing", "itchy eyes", "runny nose", "rash", "nasal congestion", "watery eyes", "itchy throat"], "severity": "Low"},
            "Food Poisoning": {"symptoms": ["nausea", "vomiting", "diarrhea", "abdominal pain", "fever", "headache", "weakness"], "severity": "Medium"},
            "Migraine": {"symptoms": ["headache", "nausea", "sensitivity to light", "dizziness", "blurred vision", "sensitivity to sound", "aura"], "severity": "Medium"},
            "Pneumonia": {"symptoms": ["cough", "fever", "shortness of breath", "chest pain", "fatigue", "sweating", "chills", "confusion"], "severity": "High"},
            "Hypertension": {"symptoms": ["headache", "dizziness", "blurred vision", "shortness of breath", "chest pain", "heart palpitations", "nosebleeds"], "severity": "High"},
            "Asthma": {"symptoms": ["shortness of breath", "chest tightness", "wheezing", "coughing", "trouble sleeping"], "severity": "Medium"},
            "Diabetes": {"symptoms": ["increased thirst", "frequent urination", "extrem hunger", "unexplained weight loss", "fatigue", "blurred vision", "slow healing"], "severity": "High"},
            "Arthritis": {"symptoms": ["joint pain", "stiffness", "swelling", "redness", "decreased range of motion"], "severity": "Medium"},
            "Gastroenteritis": {"symptoms": ["diarrhea", "nausea", "vomiting", "abdominal cramps", "fever", "headache"], "severity": "Medium"},
            "Sinusitis": {"symptoms": ["nasal congestion", "facial pain", "headache", "postnasal drip", "sore throat", "cough", "bad breath"], "severity": "Low"},
            "Bronchitis": {"symptoms": ["cough", "production of mucus", "fatigue", "shortness of breath", "slight fever", "chills", "chest discomfort"], "severity": "Medium"},
            "Urinary Tract Infection": {"symptoms": ["burning sensation when urinating", "frequent urination", "cloudy urine", "pelvic pain", "fever"], "severity": "Medium"},
            "Anemia": {"symptoms": ["fatigue", "weakness", "pale skin", "shortness of breath", "dizziness", "irregular heartbeat", "cold hands and feet"], "severity": "Medium"},
            "Thyroid Disorders": {"symptoms": ["fatigue", "weight changes", "mood swings", "hair loss", "temperature sensitivity", "heart rate changes"], "severity": "Medium"},
            "Chickenpox": {"symptoms": ["fever", "loss of appetite", "headache", "rash", "blisters", "itching"], "severity": "Medium"}
        }
        
        # Expanded Medicine database with age-specific recommendations
        self.medicine_data = {
            "Common Cold": {
                "adult": [
                    {"name": "Acetaminophen (Tylenol)", "dosage": "500mg every 4-6 hours", "purpose": "Fever and pain relief"},
                    {"name": "Ibuprofen (Advil)", "dosage": "200-400mg every 4-6 hours", "purpose": "Anti-inflammatory and pain relief"},
                    {"name": "Chlorpheniramine", "dosage": "4mg every 4-6 hours", "purpose": "Antihistamine for runny nose"},
                    {"name": "Guaifenesin (Mucinex)", "dosage": "200-400mg every 4 hours", "purpose": "Expectorant for cough"},
                    {"name": "Phenylephrine", "dosage": "10mg every 4 hours", "purpose": "Nasal decongestant"},
                    {"name": "Vitamin C", "dosage": "500-1000mg daily", "purpose": "Immune support"}
                ],
                "child": [
                    {"name": "Children's Acetaminophen", "dosage": "As per weight and age guidelines", "purpose": "Fever and pain relief"},
                    {"name": "Children's Ibuprofen", "dosage": "As per weight and age guidelines", "purpose": "Anti-inflammatory and pain relief"},
                    {"name": "Saline nasal drops", "dosage": "2-3 drops in each nostril as needed", "purpose": "Nasal congestion relief"},
                    {"name": "Honey (for children over 1)", "dosage": "1/2 to 1 teaspoon as needed", "purpose": "Cough relief"},
                    {"name": "Children's multivitamin", "dosage": "As per product guidelines", "purpose": "Immune support"}
                ],
                "senior": [
                    {"name": "Acetaminophen (Tylenol)", "dosage": "325-500mg every 4-6 hours", "purpose": "Fever and pain relief"},
                    {"name": "Guaifenesin (Mucinex)", "dosage": "200-400mg every 4 hours", "purpose": "Expectorant for cough"},
                    {"name": "Saline nasal spray", "dosage": "As needed", "purpose": "Nasal congestion relief"},
                    {"name": "Zinc lozenges", "dosage": "As per product guidelines", "purpose": "Sore throat relief"},
                    {"name": "Vitamin D", "dosage": "1000-2000 IU daily", "purpose": "Immune support"}
                ]
            },
            "Influenza": {
                "adult": [
                    {"name": "Oseltamivir (Tamiflu)", "dosage": "75mg twice daily for 5 days", "purpose": "Antiviral medication"},
                    {"name": "Acetaminophen (Tylenol)", "dosage": "500mg every 4-6 hours", "purpose": "Fever and pain relief"},
                    {"name": "Ibuprofen (Advil)", "dosage": "200-400mg every 4-6 hours", "purpose": "Anti-inflammatory and pain relief"},
                    {"name": "Guaifenesin (Mucinex)", "dosage": "200-400mg every 4 hours", "purpose": "Expectorant for cough"},
                    {"name": "Chlorpheniramine", "dosage": "4mg every 4-6 hours", "purpose": "Antihistamine for runny nose"}
                ],
                "child": [
                    {"name": "Children's Acetaminophen", "dosage": "As per weight and age guidelines", "purpose": "Fever and pain relief"},
                    {"name": "Children's Ibuprofen", "dosage": "As per weight and age guidelines", "purpose": "Anti-inflammatory and pain relief"},
                    {"name": "Saline nasal drops", "dosage": "2-3 drops in each nostril as needed", "purpose": "Nasal congestion relief"},
                    {"name": "Honey (for children over 1)", "dosage": "1/2 to 1 teaspoon as needed", "purpose": "Cough relief"}
                ],
                "senior": [
                    {"name": "Oseltamivir (Tamiflu)", "dosage": "75mg twice daily for 5 days", "purpose": "Antiviral medication"},
                    {"name": "Acetaminophen (Tylenol)", "dosage": "325-500mg every 4-6 hours", "purpose": "Fever and pain relief"},
                    {"name": "Guaifenesin (Mucinex)", "dosage": "200-400mg every 4 hours", "purpose": "Expectorant for cough"},
                    {"name": "Saline nasal spray", "dosage": "As needed", "purpose": "Nasal congestion relief"}
                ]
            },
            # Skin disease medicine data
            "Acne": {
                "adult": [
                    {"name": "Benzoyl Peroxide", "dosage": "2.5-10% cream/gel applied once or twice daily", "purpose": "Kills bacteria and reduces inflammation"},
                    {"name": "Salicylic Acid", "dosage": "0.5-2% cream/wash applied daily", "purpose": "Unclogs pores and reduces swelling"},
                    {"name": "Adapalene", "dosage": "0.1-0.3% gel applied once daily", "purpose": "Retinoid that prevents clogged pores"},
                    {"name": "Clindamycin", "dosage": "1% solution/gel applied twice daily", "purpose": "Antibiotic to reduce bacteria"},
                    {"name": "Doxycycline", "dosage": "50-100mg oral tablet twice daily", "purpose": "Oral antibiotic for moderate to severe acne"}
                ],
                "child": [
                    {"name": "Benzoyl Peroxide", "dosage": "2.5% cream applied once daily", "purpose": "Kills bacteria and reduces inflammation"},
                    {"name": "Salicylic Acid", "dosage": "0.5-1% wash applied daily", "purpose": "Unclogs pores and reduces swelling"},
                    {"name": "Erythromycin", "dosage": "2% solution applied twice daily", "purpose": "Topical antibiotic for mild acne"}
                ],
                "senior": [
                    {"name": "Benzoyl Peroxide", "dosage": "2.5-5% cream applied once daily", "purpose": "Kills bacteria and reduces inflammation"},
                    {"name": "Azelaic Acid", "dosage": "15-20% cream applied twice daily", "purpose": "Reduces swelling and kills bacteria"},
                    {"name": "Tretinoin", "dosage": "0.025% cream applied once daily", "purpose": "Retinoid that prevents clogged pores"}
                ]
            },
            "Eczema": {
                "adult": [
                    {"name": "Hydrocortisone", "dosage": "0.5-1% cream applied 1-3 times daily", "purpose": "Reduces inflammation and itching"},
                    {"name": "Tacrolimus", "dosage": "0.03-0.1% ointment applied twice daily", "purpose": "Calcineurin inhibitor for inflammation"},
                    {"name": "Cetirizine", "dosage": "10mg oral tablet once daily", "purpose": "Antihistamine to reduce itching"},
                    {"name": "Moisturizing Cream", "dosage": "Apply liberally throughout the day", "purpose": "Restores skin barrier function"},
                    {"name": "Prednisone", "dosage": "10-40mg oral tablet daily for severe cases", "purpose": "Oral steroid for severe inflammation"}
                ],
                "child": [
                    {"name": "Hydrocortisone", "dosage": "0.5-1% cream applied once daily", "purpose": "Reduces inflammation and itching"},
                    {"name": "Moisturizing Cream", "dosage": "Apply liberally throughout the day", "purpose": "Restores skin barrier function"},
                    {"name": "Cetirizine", "dosage": "5mg oral syrup once daily", "purpose": "Antihistamine to reduce itching"}
                ],
                "senior": [
                    {"name": "Hydrocortisone", "dosage": "1% cream applied 1-2 times daily", "purpose": "Reduces inflammation and itching"},
                    {"name": "Tacrolimus", "dosage": "0.03% ointment applied twice daily", "purpose": "Calcineurin inhibitor for inflammation"},
                    {"name": "Moisturizing Cream", "dosage": "Apply liberally throughout the day", "purpose": "Restores skin barrier function"}
                ]
            },
            "Psoriasis": {
                "adult": [
                    {"name": "Calcipotriene", "dosage": "0.005% cream applied twice daily", "purpose": "Vitamin D analog that slows skin cell growth"},
                    {"name": "Clobetasol", "dosage": "0.05% cream applied twice daily", "purpose": "Potent steroid to reduce inflammation"},
                    {"name": "Methotrexate", "dosage": "7.5-15mg oral tablet once weekly", "purpose": "Systemic treatment for moderate to severe psoriasis"},
                    {"name": "Coal Tar", "dosage": "1-5% shampoo/ointment applied daily", "purpose": "Slows skin cell growth and reduces scaling"},
                    {"name": "Salicylic Acid", "dosage": "3-6% cream applied daily", "purpose": "Helps remove scales"}
                ],
                "child": [
                    {"name": "Hydrocortisone", "dosage": "1% cream applied twice daily", "purpose": "Reduces inflammation and itching"},
                    {"name": "Calcipotriene", "dosage": "0.005% cream applied once daily", "purpose": "Vitamin D analog that slows skin cell growth"},
                    {"name": "Moisturizing Cream", "dosage": "Apply liberally throughout the day", "purpose": "Reduces dryness and scaling"}
                ],
                "senior": [
                    {"name": "Calcipotriene", "dosage": "0.005% cream applied twice daily", "purpose": "Vitamin D analog that slows skin cell growth"},
                    {"name": "Clobetasol", "dosage": "0.05% cream applied once daily", "purpose": "Potent steroid to reduce inflammation"},
                    {"name": "Coal Tar", "dosage": "1-3% shampoo/ointment applied daily", "purpose": "Slows skin cell growth and reduces scaling"}
                ]
            },
            "Ringworm": {
                "adult": [
                    {"name": "Clotrimazole", "dosage": "1% cream applied twice daily for 2-4 weeks", "purpose": "Antifungal medication"},
                    {"name": "Terbinafine", "dosage": "1% cream applied once or twice daily for 1-2 weeks", "purpose": "Antifungal medication"},
                    {"name": "Miconazole", "dosage": "2% cream applied twice daily for 2-4 weeks", "purpose": "Antifungal medication"},
                    {"name": "Griseofulvin", "dosage": "500mg oral tablet once daily for 4-6 weeks", "purpose": "Oral antifungal for severe cases"},
                    {"name": "Keep area clean and dry", "dosage": "Daily hygiene practice", "purpose": "Prevents fungal growth"}
                ],
                "child": [
                    {"name": "Clotrimazole", "dosage": "1% cream applied twice daily for 2-4 weeks", "purpose": "Antifungal medication"},
                    {"name": "Miconazole", "dosage": "2% cream applied twice daily for 2-4 weeks", "purpose": "Antifungal medication"},
                    {"name": "Keep area clean and dry", "dosage": "Daily hygiene practice", "purpose": "Prevents fungal growth"}
                ],
                "senior": [
                    {"name": "Clotrimazole", "dosage": "1% cream applied twice daily for 2-4 weeks", "purpose": "Antifungal medication"},
                    {"name": "Terbinafine", "dosage": "1% cream applied once or twice daily for 2-4 weeks", "purpose": "Antifungal medication"},
                    {"name": "Keep area clean and dry", "dosage": "Daily hygiene practice", "purpose": "Prevents fungal growth"}
                ]
            },
            "Rosacea": {
                "adult": [
                    {"name": "Metronidazole", "dosage": "0.75-1% gel applied once or twice daily", "purpose": "Reduces inflammation and redness"},
                    {"name": "Azelaic Acid", "dosage": "15-20% gel applied twice daily", "purpose": "Reduces inflammation and bumps"},
                    {"name": "Doxycycline", "dosage": "40mg oral tablet once daily", "purpose": "Anti-inflammatory antibiotic"},
                    {"name": "Brimonidine", "dosage": "0.33% gel applied once daily", "purpose": "Constricts blood vessels to reduce redness"},
                    {"name": "Ivermectin", "dosage": "1% cream applied once daily", "purpose": "Reduces inflammation and demodex mites"}
                ],
                "child": [
                    {"name": "Gentle skincare routine", "dosage": "Daily", "purpose": "Minimizes irritation"},
                    {"name": "Sun protection", "dosage": "Daily use of SPF 30+", "purpose": "Prevents flare-ups"}
                ],
                "senior": [
                    {"name": "Metronidazole", "dosage": "0.75% gel applied once daily", "purpose": "Reduces inflammation and redness"},
                    {"name": "Azelaic Acid", "dosage": "15% gel applied once daily", "purpose": "Reduces inflammation and bumps"},
                    {"name": "Gentle skincare routine", "dosage": "Daily", "purpose": "Minimizes irritation"}
                ]
            },
            "Melanoma": {
                "adult": [
                    {"name": "Surgical excision", "dosage": "As recommended by dermatologist", "purpose": "Primary treatment for early melanoma"},
                    {"name": "Immunotherapy", "dosage": "As prescribed by oncologist", "purpose": "Advanced melanoma treatment"},
                    {"name": "Targeted therapy", "dosage": "As prescribed by oncologist", "purpose": "For melanomas with specific genetic mutations"},
                    {"name": "Radiation therapy", "dosage": "As prescribed by oncologist", "purpose": "For certain cases of advanced melanoma"},
                    {"name": "Regular skin checks", "dosage": "Every 3-12 months", "purpose": "Monitoring for recurrence"}
                ],
                "child": [
                    {"name": "Surgical excision", "dosage": "As recommended by dermatologist", "purpose": "Primary treatment"},
                    {"name": "Regular skin checks", "dosage": "Every 3-6 months", "purpose": "Monitoring for recurrence"}
                ],
                "senior": [
                    {"name": "Surgical excision", "dosage": "As recommended by dermatologist", "purpose": "Primary treatment for early melanoma"},
                    {"name": "Immunotherapy", "dosage": "As prescribed by oncologist", "purpose": "Advanced melanoma treatment"},
                    {"name": "Regular skin checks", "dosage": "Every 3-6 months", "purpose": "Monitoring for recurrence"}
                ]
            },
            "Basal Cell Carcinoma": {
                "adult": [
                    {"name": "Surgical excision", "dosage": "As recommended by dermatologist", "purpose": "Primary treatment"},
                    {"name": "Mohs surgery", "dosage": "As recommended by dermatologist", "purpose": "For high-risk locations"},
                    {"name": "Cryotherapy", "dosage": "As recommended by dermatologist", "purpose": "Freezing cancer cells"},
                    {"name": "Topical chemotherapy", "dosage": "5% cream applied daily for 6 weeks", "purpose": "For superficial BCCs"},
                    {"name": "Photodynamic therapy", "dosage": "As recommended by dermatologist", "purpose": "Light-based treatment"}
                ],
                "child": [
                    {"name": "Surgical excision", "dosage": "As recommended by dermatologist", "purpose": "Primary treatment"},
                    {"name": "Regular skin checks", "dosage": "Every 6-12 months", "purpose": "Monitoring for recurrence"}
                ],
                "senior": [
                    {"name": "Surgical excision", "dosage": "As recommended by dermatologist", "purpose": "Primary treatment"},
                    {"name": "Mohs surgery", "dosage": "As recommended by dermatologist", "purpose": "For high-risk locations"},
                    {"name": "Regular skin checks", "dosage": "Every 6-12 months", "purpose": "Monitoring for recurrence"}
                ]
            },
            "Warts": {
                "adult": [
                    {"name": "Salicylic Acid", "dosage": "17% solution applied daily", "purpose": "Gradually removes wart tissue"},
                    {"name": "Cryotherapy", "dosage": "As recommended by dermatologist", "purpose": "Freezing treatment"},
                    {"name": "Imiquimod", "dosage": "5% cream applied 3 times weekly", "purpose": "Stimulates immune response"},
                    {"name": "Cantharidin", "dosage": "Applied by healthcare professional", "purpose": "Chemical blistering agent"},
                    {"name": "Laser treatment", "dosage": "As recommended by dermatologist", "purpose": "For resistant warts"}
                ],
                "child": [
                    {"name": "Salicylic Acid", "dosage": "17% solution applied daily", "purpose": "Gradually removes wart tissue"},
                    {"name": "Duct tape occlusion", "dosage": "Apply tape for 6 days, then remove and soak", "purpose": "Simple home treatment"},
                    {"name": "Cryotherapy", "dosage": "As recommended by dermatologist", "purpose": "Freezing treatment"}
                ],
                "senior": [
                    {"name": "Salicylic Acid", "dosage": "17% solution applied daily", "purpose": "Gradually removes wart tissue"},
                    {"name": "Cryotherapy", "dosage": "As recommended by dermatologist", "purpose": "Freezing treatment"},
                    {"name": "Laser treatment", "dosage": "As recommended by dermatologist", "purpose": "For resistant warts"}
                ]
            },
            "Hives": {
                "adult": [
                    {"name": "Cetirizine", "dosage": "10mg oral tablet once daily", "purpose": "Antihistamine to reduce itching and swelling"},
                    {"name": "Loratadine", "dosage": "10mg oral tablet once daily", "purpose": "Antihistamine to reduce symptoms"},
                    {"name": "Fexofenadine", "dosage": "180mg oral tablet once daily", "purpose": "Antihistamine for chronic hives"},
                    {"name": "Diphenhydramine", "dosage": "25-50mg oral tablet as needed", "purpose": "For severe itching at bedtime"},
                    {"name": "Prednisone", "dosage": "20-40mg oral tablet daily for severe cases", "purpose": "Oral steroid for severe inflammation"}
                ],
                "child": [
                    {"name": "Cetirizine", "dosage": "5-10mg oral syrup/tablet once daily", "purpose": "Antihistamine to reduce itching and swelling"},
                    {"name": "Loratadine", "dosage": "5-10mg oral syrup/tablet once daily", "purpose": "Antihistamine to reduce symptoms"},
                    {"name": "Cool compresses", "dosage": "Apply as needed", "purpose": "Soothes itching"}
                ],
                "senior": [
                    {"name": "Cetirizine", "dosage": "10mg oral tablet once daily", "purpose": "Antihistamine to reduce itching and swelling"},
                    {"name": "Loratadine", "dosage": "10mg oral tablet once daily", "purpose": "Antihistamine to reduce symptoms"},
                    {"name": "Fexofenadine", "dosage": "180mg oral tablet once daily", "purpose": "Antihistamine for chronic hives"}
                ]
            },
            "Vitiligo": {
                "adult": [
                    {"name": "Topical corticosteroids", "dosage": "Applied once or twice daily", "purpose": "May help repigment skin"},
                    {"name": "Calcineurin inhibitors", "dosage": "Applied twice daily", "purpose": "Alternative to steroids for sensitive areas"},
                    {"name": "Narrowband UVB phototherapy", "dosage": "2-3 times weekly", "purpose": "Light therapy to stimulate repigmentation"},
                    {"name": "Excimer laser", "dosage": "2-3 times weekly", "purpose": "Targeted light therapy"},
                    {"name": "Depigmentation therapy", "dosage": "For extensive vitiligo", "purpose": "Lightens remaining pigmented skin"}
                ],
                "child": [
                    {"name": "Topical corticosteroids", "dosage": "Applied once daily", "purpose": "May help repigment skin"},
                    {"name": "Calcineurin inhibitors", "dosage": "Applied twice daily", "purpose": "Alternative to steroids for sensitive areas"},
                    {"name": "Sun protection", "dosage": "Daily use of SPF 30+", "purpose": "Protects depigmented skin"}
                ],
                "senior": [
                    {"name": "Topical corticosteroids", "dosage": "Applied once daily", "purpose": "May help repigment skin"},
                    {"name": "Calcineurin inhibitors", "dosage": "Applied twice daily", "purpose": "Alternative to steroids for sensitive areas"},
                    {"name": "Cosmetic cover-ups", "dosage": "As needed", "purpose": "Improves appearance"}
                ]
            }
        }
        
        # Disease prevention and cure information
        self.prevention_data = {
            "Common Cold": {
                "prevention": [
                    "Wash hands frequently with soap and water",
                    "Avoid close contact with sick people",
                    "Cover your mouth and nose when coughing or sneezing",
                    "Avoid touching your face with unwashed hands",
                    "Disinfect frequently touched surfaces",
                    "Maintain a healthy lifestyle with proper nutrition and sleep"
                ],
                "cure": [
                    "Get plenty of rest",
                    "Stay hydrated by drinking fluids",
                    "Use over-the-counter cold medicines for symptom relief",
                    "Gargle with salt water for sore throat",
                    "Use saline nasal drops or spray for congestion",
                    "Use a humidifier to add moisture to the air"
                ]
            },
            "Influenza": {
                "prevention": [
                    "Get annual flu vaccination",
                    "Wash hands frequently with soap and water",
                    "Avoid close contact with sick people",
                    "Cover your mouth and nose when coughing or sneezing",
                    "Stay home when you are sick",
                    "Clean and disinfect frequently touched surfaces"
                ],
                "cure": [
                    "Antiviral medications (prescribed by doctor)",
                    "Get plenty of rest",
                    "Stay hydrated by drinking fluids",
                    "Use over-the-counter medicines for symptom relief",
                    "Use a humidifier to ease breathing",
                    "Take warm baths or use heating pads for muscle aches"
                ]
            },
            # Skin disease prevention data
            "Acne": {
                "prevention": [
                    "Wash face twice daily with gentle cleanser",
                    "Avoid picking or squeezing pimples",
                    "Use non-comedogenic skincare products",
                    "Shower after sweating heavily",
                    "Keep hair clean and away from face",
                    "Avoid touching face throughout the day"
                ],
                "cure": [
                    "Topical treatments containing benzoyl peroxide or salicylic acid",
                    "Prescription medications like retinoids or antibiotics",
                    "Consistent skincare routine",
                    "Professional treatments like chemical peels or light therapy",
                    "In severe cases, isotretinoin may be prescribed"
                ]
            },
            "Eczema": {
                "prevention": [
                    "Moisturize skin regularly",
                    "Use gentle, fragrance-free skincare products",
                    "Avoid hot showers and harsh soaps",
                    "Identify and avoid triggers like certain fabrics or foods",
                    "Use humidifier in dry environments",
                    "Manage stress through relaxation techniques"
                ],
                "cure": [
                    "Topical corticosteroids to reduce inflammation",
                    "Moisturizers to repair skin barrier",
                    "Antihistamines to control itching",
                    "Immunosuppressants for severe cases",
                    "Phototherapy for persistent eczema",
                    "Bleach baths to reduce bacteria on skin"
                ]
            },
            "Psoriasis": {
                "prevention": [
                    "Moisturize skin regularly",
                    "Avoid skin injuries and sunburns",
                    "Manage stress through meditation or yoga",
                    "Limit alcohol consumption",
                    "Avoid smoking",
                    "Maintain healthy weight"
                ],
                "cure": [
                    "Topical treatments like corticosteroids and vitamin D analogs",
                    "Phototherapy with ultraviolet light",
                    "Systemic medications for moderate to severe cases",
                    "Biologic drugs that target specific parts of immune system",
                    "Lifestyle modifications to reduce triggers"
                ]
            },
            "Ringworm": {
                "prevention": [
                    "Keep skin clean and dry",
                    "Avoid sharing personal items like towels",
                    "Wear breathable clothing",
                    "Avoid walking barefoot in public areas",
                    "Treat pets if they have fungal infections",
                    "Disinfect surfaces regularly"
                ],
                "cure": [
                    "Antifungal creams like clotrimazole or terbinafine",
                    "Oral antifungal medications for severe cases",
                    "Keep affected area clean and dry",
                    "Wash clothing and bedding in hot water",
                    "Complete full course of treatment to prevent recurrence"
                ]
            },
            "Rosacea": {
                "prevention": [
                    "Identify and avoid triggers like spicy foods, alcohol, heat",
                    "Use gentle skincare products",
                    "Protect skin from sun with SPF 30+",
                    "Avoid extreme temperatures",
                    "Manage stress through relaxation techniques",
                    "Keep a diary to identify personal triggers"
                ],
                "cure": [
                    "Topical medications like metronidazole or azelaic acid",
                    "Oral antibiotics for inflammation",
                    "Laser therapy for visible blood vessels",
                    "Gentle skincare routine",
                    "Avoidance of known triggers",
                    "In severe cases, isotretinoin may be prescribed"
                ]
            }
        }
        
        # Health tips database
        self.health_tips = {
            "General": [
                "Get at least 7-8 hours of sleep each night",
                "Stay hydrated by drinking 8 glasses of water daily",
                "Eat a balanced diet rich in fruits and vegetables",
                "Exercise regularly for at least 30 minutes most days",
                "Manage stress through meditation or relaxation techniques",
                "Avoid smoking and limit alcohol consumption",
                "Wash your hands frequently to prevent infections",
                "Get regular health check-ups and screenings"
            ],
            "fever": [
                "Stay hydrated with water, broth, or electrolyte solutions",
                "Get plenty of rest to help your body fight infection",
                "Use a damp cloth on your forehead for comfort",
                "Take over-the-counter fever reducers as directed",
                "Wear lightweight clothing and keep room temperature comfortable",
                "Take a lukewarm bath to help reduce fever"
            ],
            "cough": [
                "Stay hydrated to thin mucus secretions",
                "Use a humidifier to add moisture to the air",
                "Avoid irritants like smoke and strong perfumes",
                "Try honey in warm water or tea for natural relief",
                "Prop up your head with extra pillows when sleeping",
                "Consider over-the-counter cough medicines as needed"
            ],
            "headache": [
                "Rest in a quiet, dark room",
                "Apply a cold or warm compress to your forehead or neck",
                "Stay hydrated by drinking water",
                "Practice relaxation techniques like deep breathing",
                "Massage your temples and neck muscles",
                "Consider over-the-counter pain relievers as directed"
            ],
            "High Severity": [
                "Seek immediate medical attention for severe symptoms",
                "Go to the nearest emergency room or call emergency services",
                "Do not attempt to self-treat serious conditions",
                "Follow all instructions from healthcare professionals",
                "Keep a list of your medications and allergies handy",
                "Inform emergency personnel of any pre-existing conditions"
            ],
            "Skin Care": [
                "Cleanse your skin gently twice daily",
                "Moisturize regularly to maintain skin barrier",
                "Use sunscreen with SPF 30+ daily",
                "Avoid picking at skin lesions",
                "Stay hydrated to maintain skin health",
                "Eat a balanced diet rich in antioxidants"
            ]
        }
        
        # symptoms list
        self.symptoms_list = [
            "fever", "headache", "cough", "fatigue", "sore throat", 
            "runny nose", "sneezing", "body aches", "chills", "sweating",
            "nausea", "vomiting", "diarrhea", "abdominal pain", "rash",
            "joint pain", "shortness of breath", "chest pain", "loss of taste",
            "dizziness", "blurred vision", "itchy eyes", "congestion", "loss of smell",
            "muscle pain", "swollen glands", "eye pain", "nasal congestion", "watery eyes",
            "itchy throat", "weakness", "sensitivity to light", "aura", "wheezing",
            "chest tightness", "increased thirst", "frequent urination", "extrem hunger",
            "unexplained weight loss", "slow healing", "stiffness", "swelling", "redness",
            "decreased range of motion", "abdominal cramps", "postnasal drip", "bad breath",
            "production of mucus", "burning sensation when urinating", "cloudy urine",
            "pelvic pain", "pale skin", "irregular heartbeat", "cold hands and feet",
            "mood swings", "hair loss", "temperature sensitivity", "heart rate changes",
            "loss of appetite", "blisters", "itching", "confusion", "heart palpitations",
            "nosebleeds", "trouble sleeping", "sensitivity to sound"
        ]
        
        # Real hospital data for Roorkee and Haridwar
        self.hospital_data = {
            "Roorkee": [
                {"name": "Aarogyam Hospital & Medical College", "address": "NH-73, Village Karondhi Post Bhagwanpur, Roorkee"},
    {"name": "Abhilasha Eye Hospital", "address": "Railway Station Road, Roorkee"},
    {"name": "Bhagwati Hospital", "address": "Chaw Mandi, Roorkee"},
    {"name": "Bhatnagar Nursing Home", "address": "Ganeshpur, Roorkee"},
    {"name": "Eye-Q Super Specialty Eye Hospital", "address": "Chanderpuri, Near Sindhi Sweets, Roorkee"},
    {"name": "Vedanta Jyoti Eye Hospital", "address": "Chawmandi, Near Bharat Furniture, Roorkee"},
    {"name": "Naveen Eye Hospital", "address": "Dehradun Road, Malviya Chowk, Roorkee"},
    {"name": "Vinay Vishal Health Care", "address": "Gandhi Nagar / Near Azaad Nagar Chowk, Dehradun Road, Roorkee"},
    {"name": "Matrachhaya Hospital", "address": "Shakumbari Enclave, Mohammed Pur, Roorkee"},
    {"name": "Quadra Hospital", "address": "Roorkee (multi-specialty)"}
    
                
            ],
            "Haridwar": [
                {"name": "District Hospital Haridwar", "address": "Haridwar H.O., Haridwar"},
  {"name": "Ramakrishna Mission Sevashrama Hospital", "address": "Kankhal, Haridwar"},
  {"name": "Metro Hospital & Heart Institute", "address": "Sidcul, Haridwar"},
  {"name": "Prem Hospital Super Specialty & Trauma Centre", "address": "Khanna Nagar (in front of Jagat Petrol Pump), Haridwar"},
  {"name": "Vinayak Hospital", "address": "Haridwar (exact locality not specified)"},
  {"name": "City Hospital Haridwar", "address": "Haridwar (since 1996)"},
  {"name": "Government Hospital", "address": "NH-58, Bahadrabad, Haridwar"},
  {"name": "Aryavrat Hospital", "address": "Haridwar (exact address not specified)"},
  {"name": "Harmilap Mission Govt. Hospital", "address": "Near Har-Ki-Pauri, Haridwar"},
  {"name": "Shri Swami Bhumanand Hospital", "address": "Jwalapur (National Highway 58), Haridwar"}
            ]
        }
        
        # Chatbot responses database
        self.chatbot_responses = {
            "greeting": [
                "Hello! I'm Medison AI, your healthcare assistant. How can I help you today?",
                "Hi there! I'm here to assist with your health concerns. What can I help you with?",
                "Welcome to Medison AI! How can I assist with your healthcare needs today?"
            ],
            "emergery": [
                "This sounds serious. Please seek immediate medical attention or call emergency services right away.",
                "For urgent medical concerns, please contact emergency services or go to the nearest hospital immediately.",
                "Your symptoms require immediate medical attention. Please go to the nearest emergency room or call for help."
            ],
            "symptoms": {
                "fever": "Fever is often a sign of infection. Stay hydrated, rest, and monitor your temperature. If it's above 103°F or lasts more than 3 days, see a doctor.",
                "cough": "Coughs can be caused by various conditions. Stay hydrated, use a humidifier, and avoid irritants. If it persists or you have difficulty breathing, see a doctor.",
                "headache": "For headaches, rest in a quiet room, apply a cold compress, and stay hydrated. If headaches are severe, frequent, or accompanied by other symptoms, see a doctor."
            },
            "conditions": {
                "cold": "For a common cold, rest, stay hydrated, and use over-the-counter remedies for symptom relief. Most colds resolve within 7-10 days.",
                "flu": "Influenza can be serious. Rest, stay hydrated, and consider antiviral medication if started early. Seek medical attention if symptoms are severe.",
                "allergy": "For allergies, avoid triggers, use antihistamines, and keep windows closed during high pollen seasons. See a doctor if symptoms are severe."
            },
            "prevention": {
                "prevent": "Good prevention includes hand washing, vaccinations, healthy diet, regular exercise, and adequate sleep.",
                "vaccine": "Vaccinations are important for preventing many diseases. Talk to your doctor about recommended vaccines for your age and health status."
            },
            "medication": {
                "medicine": "Always take medications as prescribed by your doctor. Don't share medications and be aware of potential side effects.",
                "side effect": "If you experience side effects from medication, contact your doctor. Do not stop prescribed medication without consulting your doctor first."
            },
            "skin": {
                "acne": "Acne is a common skin condition that occurs when hair follicles become clogged with oil and dead skin cells. Treatment includes topical medications, oral medications, and lifestyle changes. Avoid picking at acne to prevent scarring.",
                "eczema": "Eczema (atopic dermatitis) is a condition that makes your skin red and itchy. It's common in children but can occur at any age. Treatment focuses on moisturizing the skin, avoiding triggers, and using medicated creams.",
                "psoriasis": "Psoriasis is a skin disease that causes red, itchy scaly patches, most commonly on the knees, elbows, trunk and scalp. Treatment options include topical therapy, phototherapy, and systemic medications.",
                "rash": "Rashes can have many causes including allergies, infections, and skin conditions. Keep the area clean and dry, avoid scratching, and see a doctor if the rash is severe or doesn't improve.",
                "skin cancer": "Skin cancer is the abnormal growth of skin cells, most often developing on skin exposed to the sun. Regular skin checks and sun protection are important for prevention. See a dermatologist for any changing or suspicious moles."
            },
            "fallback": [
                "I'm not sure I understand. Could you provide more details about your health concern?",
                "I specialize in healthcare questions. Could you tell me more about your symptoms or health issue?",
                "I'd like to help with your health concern. Could you provide more specific information?"
            ]
        }
        
        self.selected_symptoms = []
        self.create_widgets()
        
        # Check if user needs to be created
        if not self.current_user:
            self.create_user_profile()
        
    def load_user_data(self):
        """Load user data from JSON file if it exists"""
        if os.path.exists(self.history_file):
            try:
                with open(self.history_file, 'r') as f:
                    self.user_data = json.load(f)
                # For simplicity, use the first user if available
                if self.user_data:
                    self.current_user = list(self.user_data.keys())[0]
            except:
                self.user_data = {}
        else:
            self.user_data = {}
    
    def save_user_data(self):
        """Save user data to JSON file"""
        try:
            with open(self.history_file, 'w') as f:
                json.dump(self.user_data, f, indent=4)
        except Exception as e:
            messagebox.showerror("Save Error", f"Could not save user data: {str(e)}")
    
    def create_user_profile(self):
        """Create a new user profile"""
        dialog = UserProfileDialog(self.root)
        self.root.wait_window(dialog.top)
        
        if dialog.user_data:
            user_id = f"{dialog.user_data['name']}_{dialog.user_data['age']}"
            self.user_data[user_id] = {
                "profile": dialog.user_data,
                "history": []
            }
            self.current_user = user_id
            self.save_user_data()
            self.update_user_display()
    
    def update_user_display(self):
        """Update the user info display in the header"""
        if self.current_user:
            profile = self.user_data[self.current_user]["profile"]
            self.user_label.config(
                text=f"User: {profile['name']} ({profile['age']}, {profile['gender']}) | History: {len(self.user_data[self.current_user]['history'])} records"
            )
    
    def create_widgets(self):
        # Create main container with padding
        main_container = tk.Frame(self.root, bg="#0f7192")
        main_container.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)
        
        # Header
        header_frame = tk.Frame(main_container, bg="#2c7fb8", height=90)
        header_frame.pack(fill=tk.X, pady=(0, 15))
        header_frame.pack_propagate(False)
        
        header_content = tk.Frame(header_frame, bg="#2c7fb8")
        header_content.pack(fill=tk.BOTH, expand=True, padx=15)
        
        title_label = tk.Label(header_content, text=" MEDISON AI - Healthcare Assistant", 
                              font=("New Roman Times", 18, "bold"), fg="white", bg="#001421")
        title_label.pack(side=tk.LEFT, pady=10)
        
        # User info display
        user_info_frame = tk.Frame(header_content, bg="#2c7fb8")
        user_info_frame.pack(side=tk.RIGHT, pady=10)
        
        self.user_label = tk.Label(user_info_frame, text="No user profile", 
                                  font=("Arial", 9), fg="white", bg="#2c7fb8")
        self.user_label.pack(side=tk.TOP, anchor=tk.E)
        
        user_buttons_frame = tk.Frame(user_info_frame, bg="#2c7fb8")
        user_buttons_frame.pack(side=tk.BOTTOM, pady=(5, 0))
        
        new_user_btn = ttk.Button(user_buttons_frame, text="New User", width=10,
                                 command=self.create_user_profile, style='Action.TButton')
        new_user_btn.pack(side=tk.LEFT, padx=2)
        
        history_btn = ttk.Button(user_buttons_frame, text="View History", width=10,
                                command=self.view_history, style='Action.TButton')
        history_btn.pack(side=tk.LEFT, padx=2)
        
        # Update user display if we have a user
        if self.current_user:
            self.update_user_display()
        
        # Create notebook for tabs with adjusted padding
        self.notebook = ttk.Notebook(main_container)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        
        # Create tabs - removed live_skin_tab
        self.symptoms_tab = ttk.Frame(self.notebook, padding=8)
        self.results_tab = ttk.Frame(self.notebook, padding=8)
        self.medicine_tab = ttk.Frame(self.notebook, padding=8)
        self.history_tab = ttk.Frame(self.notebook, padding=8)
        self.prevention_tab = ttk.Frame(self.notebook, padding=8)
        self.chatbot_tab = ttk.Frame(self.notebook, padding=8)
        self.skin_tab = ttk.Frame(self.notebook, padding=8)
        self.medical_reports_tab = ttk.Frame(self.notebook, padding=8)  # New medical reports tab
        
        self.notebook.add(self.symptoms_tab, text="Symptom Checker")
        self.notebook.add(self.results_tab, text="Diagnosis Results")
        self.notebook.add(self.medicine_tab, text="Medicine Recommendations")
        self.notebook.add(self.history_tab, text="Health History")
        self.notebook.add(self.prevention_tab, text="Prevention & Care")
        self.notebook.add(self.chatbot_tab, text="AI Chatbot")
        self.notebook.add(self.skin_tab, text="Skin Disease Detection")
        self.notebook.add(self.medical_reports_tab, text="Medical Reports Analysis")  # Add medical reports tab
        
        # Build each tab
        self.build_symptoms_tab()
        self.build_results_tab()
        self.build_medicine_tab()
        self.build_history_tab()
        self.build_prevention_tab()
        self.build_chatbot_tab()
        self.build_skin_tab()
        self.build_medical_reports_tab()  # Build medical reports tab
        
        # Footer
        footer_frame = tk.Frame(main_container, bg="#093d5f", height=35)
        footer_frame.pack(fill=tk.X, pady=(15, 0))
        footer_frame.pack_propagate(False)
        
        footer_label = tk.Label(footer_frame, 
                               text="⚠️ Disclaimer: This is a demo application for educational purposes only. Always consult a healthcare professional before taking any medication.",
                               font=("Arial", 7), fg="white", bg="#2c7fb8", wraplength=800)
        footer_label.pack(pady=8)
        
    def build_medical_reports_tab(self):
        """Build the medical reports analysis tab with side-by-side layout"""
        # Main container with side-by-side layout
        main_container = tk.Frame(self.medical_reports_tab, bg="white")
        main_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Left panel for file upload and display
        left_panel = tk.Frame(main_container, bg="white", width=400)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        left_panel.pack_propagate(False)
        
        # Right panel for analysis results
        right_panel = tk.Frame(main_container, bg="white", width=400)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        right_panel.pack_propagate(False)
        
        # Left panel content
        reports_card = ttk.Frame(left_panel, style='Card.TFrame')
        reports_card.pack(fill=tk.BOTH, expand=True)
        
        reports_inner = tk.Frame(reports_card, bg="white", padx=12, pady=12)
        reports_inner.pack(fill=tk.BOTH, expand=True)
        
        reports_title = ttk.Label(reports_inner, text="Medical Reports Analysis", style='Subtitle.TLabel')
        reports_title.pack(anchor=tk.W, pady=(0, 8))
        
        # Instructions
        instructions = tk.Label(reports_inner, 
                               text="Upload lab reports, medical images, or prescriptions for analysis. The AI will extract and interpret the information.",
                               font=("Arial", 9), bg="white", wraplength=350)
        instructions.pack(anchor=tk.W, pady=(0, 12))
        
        # File type selection
        file_type_frame = tk.Frame(reports_inner, bg="white")
        file_type_frame.pack(fill=tk.X, pady=(0, 8))
        
        tk.Label(file_type_frame, text="File Type:", bg="white", font=("Arial", 9)).pack(side=tk.LEFT)
        self.file_type_var = tk.StringVar(value="Lab Report")
        file_type_combo = ttk.Combobox(file_type_frame, textvariable=self.file_type_var, 
                                      values=["Lab Report", "Prescription", "Medical Image", "X-Ray", "CT Scan"], 
                                      state="readonly", width=15)
        file_type_combo.pack(side=tk.LEFT, padx=8)
        
        # Upload section
        upload_frame = tk.Frame(reports_inner, bg="white")
        upload_frame.pack(fill=tk.X, pady=(0, 12))
        
        upload_btn = ttk.Button(upload_frame, text="Upload File", style='Action.TButton',
                               command=self.upload_medical_file)
        upload_btn.pack(side=tk.LEFT, padx=(0, 10))
        
        self.upload_status = tk.Label(upload_frame, text="No file uploaded", 
                                     font=("Arial", 8), bg="white", fg="gray")
        self.upload_status.pack(side=tk.LEFT)
        
        # File display
        self.file_frame = tk.Frame(reports_inner, bg="white", relief=tk.SUNKEN, height=300)
        self.file_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 12))
        self.file_frame.pack_propagate(False)
        
        self.file_label = tk.Label(self.file_frame, text="File preview will appear here", 
                                  bg="#f0f0f0", fg="gray", wraplength=350)
        self.file_label.pack(expand=True)
        
        # Analysis button
        analyze_btn = ttk.Button(reports_inner, text="Analyze File", style='Action.TButton',
                                command=self.analyze_medical_file)
        analyze_btn.pack(pady=(0, 12))
        
        # Right panel content - Results section
        results_card = ttk.Frame(right_panel, style='Card.TFrame')
        results_card.pack(fill=tk.BOTH, expand=True)
        
        results_inner = tk.Frame(results_card, bg="white", padx=12, pady=12)
        results_inner.pack(fill=tk.BOTH, expand=True)
        
        results_title = ttk.Label(results_inner, text="Analysis Results", style='Subtitle.TLabel')
        results_title.pack(anchor=tk.W, pady=(0, 8))
        
        # Create a text widget for results with scrollbar
        text_frame = tk.Frame(results_inner, bg="white")
        text_frame.pack(fill=tk.BOTH, expand=True)
        
        self.report_text = tk.Text(text_frame, font=("Arial", 9), wrap=tk.WORD, 
                                  bg="#f9f9f9", relief=tk.SUNKEN)
        report_scrollbar = ttk.Scrollbar(text_frame, orient=tk.VERTICAL, command=self.report_text.yview)
        self.report_text.configure(yscrollcommand=report_scrollbar.set)
        
        self.report_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        report_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Add initial text
        self.report_text.insert(tk.END, "Analysis results will appear here after processing.")
        self.report_text.config(state=tk.DISABLED)
        
        # Save button
        save_btn = ttk.Button(results_inner, text="Save to History", style='Action.TButton',
                             command=self.save_report_analysis)
        save_btn.pack(pady=(12, 0))
        
    def upload_medical_file(self):
        """Handle medical file upload - now accepts both images and PDFs"""
        file_types = [
            ("All supported files", "*.jpg *.jpeg *.png *.bmp *.pdf *.tiff"),
            ("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff"),
            ("PDF files", "*.pdf"),
            ("All files", "*.*")
        ]
        
        file_path = filedialog.askopenfilename(
            title="Select Medical File",
            filetypes=file_types
        )
        
        if file_path:
            try:
                self.current_medical_file = file_path
                file_name = os.path.basename(file_path)
                self.upload_status.config(text=f"Uploaded: {file_name}")
                
                # Display preview if it's an image
                if file_path.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                    image = Image.open(file_path)
                    image.thumbnail((350, 300))
                    self.tk_file_image = ImageTk.PhotoImage(image)
                    self.file_label.config(image=self.tk_file_image, text="")
                elif file_path.lower().endswith('.pdf'):
                    # For PDFs, show a PDF icon or message
                    self.file_label.config(
                        image=None, 
                        text=f"PDF File: {file_name}\n\nClick 'Analyze' to process this document",
                        font=("Arial", 10)
                    )
                else:
                    self.file_label.config(image=None, text=f"File: {file_name}\n(Preview not available for this file type)")
                
            except Exception as e:
                messagebox.showerror("Error", f"Could not open file: {str(e)}")
    
    def analyze_medical_file(self):
        """Analyze the uploaded medical file"""
        if not hasattr(self, 'current_medical_file'):
            messagebox.showinfo("No File", "Please upload a file first.")
            return
        
        # Clear previous results
        self.report_text.config(state=tk.NORMAL)
        self.report_text.delete(1.0, tk.END)
        
        try:
            file_type = self.file_type_var.get()
            file_path = self.current_medical_file
            
            # Simulate processing
            self.report_text.insert(tk.END, f"Analyzing {file_type}...\n\n")
            self.root.update()
            
            # Simulate analysis based on file type
            if file_type == "Lab Report":
                analysis = self.analyze_lab_report(file_path)
            elif file_type == "Prescription":
                analysis = self.analyze_prescription(file_path)
            elif file_type in ["Medical Image", "X-Ray", "CT Scan"]:
                analysis = self.analyze_medical_image(file_path, file_type)
            else:
                analysis = "File type not supported for analysis."
            
            # Display results
            self.report_text.insert(tk.END, analysis)
            
        except Exception as e:
            self.report_text.insert(tk.END, f"Error during analysis: {str(e)}")
        
        self.report_text.config(state=tk.DISABLED)
    
    def analyze_lab_report(self, file_path):
        """Simulate lab report analysis"""
        # In a real implementation, this would use OCR and NLP to extract and interpret data
        analysis = "LAB REPORT ANALYSIS\n"
        analysis += "=" * 20 + "\n\n"
        
        # Simulate extracted data
        analysis += "Extracted Values:\n"
        analysis += "- Hemoglobin: 14.2 g/dL (Normal: 12.0-16.0 g/dL)\n"
        analysis += "- White Blood Cells: 6,800 cells/μL (Normal: 4,500-11,000 cells/μL)\n"
        analysis += "- Platelets: 250,000/μL (Normal: 150,000-450,000/μL)\n"
        analysis += "- Glucose: 98 mg/dL (Normal: 70-100 mg/dL)\n"
        analysis += "- Cholesterol: 190 mg/dL (Normal: <200 mg/dL)\n\n"
        
        analysis += "Interpretation:\n"
        analysis += "All values are within normal ranges. No significant abnormalities detected.\n"
        analysis += "Recommend maintaining current healthy lifestyle with regular exercise\n"
        analysis += "and balanced nutrition.\n\n"
        
        analysis += "Next Steps:\n"
        analysis += "- Continue regular health check-ups annually\n"
        analysis += "- Monitor cholesterol levels as you approach middle age\n"
        analysis += "- Maintain healthy diet and exercise routine\n"
        
        return analysis
    
    def analyze_prescription(self, file_path):
        """Simulate prescription analysis"""
        # In a real implementation, this would use OCR to extract medication information
        analysis = "PRESCRIPTION ANALYSIS\n"
        analysis += "=" * 20 + "\n\n"
        
        # Simulate extracted data
        analysis += "Extracted Medications:\n"
        analysis += "- Amoxicillin 500mg: Take 1 tablet three times daily for 7 days\n"
        analysis += "- Ibuprofen 400mg: Take 1 tablet as needed for pain (max 3 per day)\n"
        analysis += "- Guaifenesin 200mg: Take 2 tablets every 4 hours for cough\n\n"
        
        analysis += "Medication Guidance:\n"
        analysis += "1. Complete the full course of antibiotics even if symptoms improve\n"
        analysis += "2. Take ibuprofen with food to avoid stomach upset\n"
        analysis += "3. Drink plenty of water while taking guaifenesin\n"
        analysis += "4. Avoid alcohol while taking antibiotics\n\n"
        
        analysis += "Potential Interactions:\n"
        analysis += "No significant drug interactions detected between these medications.\n"
        
        return analysis
    
    def analyze_medical_image(self, file_path, image_type):
        """Simulate medical image analysis"""
        analysis = f"{image_type.upper()} ANALYSIS\n"
        analysis += "=" * 20 + "\n\n"
        
        if image_type == "X-Ray":
            analysis += "Findings:\n"
            analysis += "- No fractures or dislocations detected\n"
            analysis += "- Lung fields appear clear with no signs of infection\n"
            analysis += "- Cardiac silhouette within normal limits\n"
            analysis += "- No abnormal masses or opacities observed\n\n"
            
            analysis += "Impression:\n"
            analysis += "Normal chest X-ray with no acute cardiopulmonary process.\n"
            
        elif image_type == "CT Scan":
            analysis += "Findings:\n"
            analysis += "- No intracranial hemorrhage or mass effect\n"
            analysis += "- Ventricular system normal in size and configuration\n"
            analysis += "- No evidence of acute infarction\n"
            analysis += "- Gray-white matter differentiation is preserved\n\n"
            
            analysis += "Impression:\n"
            analysis += "Unremarkable CT scan of the head without contrast.\n"
            
        else:  # General medical image
            analysis += "Image analysis completed.\n"
            analysis += "No significant abnormalities detected.\n"
            analysis += "Please consult with a healthcare professional for detailed interpretation.\n"
        
        return analysis
    
    def save_report_analysis(self):
        """Save the report analysis to history"""
        if not hasattr(self, 'current_medical_file'):
            messagebox.showinfo("No Analysis", "Please analyze a file first.")
            return
        
        if not self.current_user:
            messagebox.showwarning("User Profile Required", "Please create a user profile first.")
            self.create_user_profile()
            if not self.current_user:
                return
        
        # Get the analysis text
        analysis_text = self.report_text.get(1.0, tk.END)
        if "Analysis results will appear here" in analysis_text:
            messagebox.showinfo("No Analysis", "Please analyze a file first.")
            return
        
        # Save to history
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
        file_name = os.path.basename(self.current_medical_file)
        file_type = self.file_type_var.get()
        
        history_entry = {
            "timestamp": timestamp,
            "type": f"Medical Report Analysis - {file_type}",
            "file_name": file_name,
            "analysis": analysis_text
        }
        
        self.user_data[self.current_user]["history"].append(history_entry)
        self.save_user_data()
        self.update_user_display()
        
        messagebox.showinfo("Success", "Report analysis saved to history.")
    
    def build_skin_tab(self):
        """Build the skin disease detection tab"""
        skin_card = ttk.Frame(self.skin_tab, style='Card.TFrame')
        skin_card.pack(fill=tk.BOTH, expand=True)
        
        skin_inner = tk.Frame(skin_card, bg="white", padx=12, pady=12)
        skin_inner.pack(fill=tk.BOTH, expand=True)
        
        skin_title = ttk.Label(skin_inner, text="Skin Disease Detection", style='Subtitle.TLabel')
        skin_title.pack(anchor=tk.W, pady=(0, 8))
        
        # Instructions
        instructions = tk.Label(skin_inner, 
                               text="Upload an image of your skin condition for analysis. The AI will attempt to identify the condition and provide recommendations.",
                               font=("Arial", 9), bg="white", wraplength=700)
        instructions.pack(anchor=tk.W, pady=(0, 12))
        
        # Image upload section
        upload_frame = tk.Frame(skin_inner, bg="white")
        upload_frame.pack(fill=tk.X, pady=(0, 12))
        
        upload_btn = ttk.Button(upload_frame, text="Upload Image", style='Action.TButton',
                               command=self.upload_skin_image)
        upload_btn.pack(side=tk.LEFT, padx=(0, 10))
        
        self.upload_status = tk.Label(upload_frame, text="No image uploaded", 
                                     font=("Arial", 8), bg="white", fg="gray")
        self.upload_status.pack(side=tk.LEFT)
        
        # Image display
        self.image_frame = tk.Frame(skin_inner, bg="white", relief=tk.SUNKEN, height=200)
        self.image_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 12))
        self.image_frame.pack_propagate(False)
        
        self.image_label = tk.Label(self.image_frame, text="Image will appear here", 
                                   bg="#f0f0f0", fg="gray")
        self.image_label.pack(expand=True)
        
        # Analysis button
        analyze_btn = ttk.Button(skin_inner, text="Analyze Image", style='Action.TButton',
                                command=self.analyze_skin_image)
        analyze_btn.pack(pady=(0, 12))
        
        # Results section
        results_frame = tk.Frame(skin_inner, bg="white")
        results_frame.pack(fill=tk.BOTH, expand=True)
        
        results_title = ttk.Label(results_frame, text="Analysis Results", style='Subtitle.TLabel')
        results_title.pack(anchor=tk.W, pady=(0, 8))
        
        # Create a treeview for results
        tree_frame = tk.Frame(results_frame, bg="white")
        tree_frame.pack(fill=tk.BOTH, expand=True)
        
        columns = ("disease", "confidence")
        self.skin_tree = ttk.Treeview(tree_frame, columns=columns, show="headings", 
                                     height=5, style='Custom.Treeview')
        
        self.skin_tree.heading("disease", text="Possible Condition")
        self.skin_tree.heading("confidence", text="Confidence Level")
        
        self.skin_tree.column("disease", width=200, minwidth=160)
        self.skin_tree.column("confidence", width=120, minwidth=100)
        
        # Add scrollbar to treeview
        tree_scroll = ttk.Scrollbar(tree_frame, orient=tk.VERTICAL, command=self.skin_tree.yview)
        self.skin_tree.configure(yscrollcommand=tree_scroll.set)
        
        self.skin_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        tree_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Medicine recommendations button
        med_btn = ttk.Button(results_frame, text="View Medicine Recommendations", 
                            style='Action.TButton', command=self.show_skin_medicine)
        med_btn.pack(pady=(8, 0))
        
    def upload_skin_image(self):
        """Handle image upload for skin disease detection"""
        file_path = filedialog.askopenfilename(
            title="Select Skin Image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")]
        )
        
        if file_path:
            try:
                # Open and resize the image
                image = Image.open(file_path)
                image.thumbnail((400, 300))  # Resize for display
                
                # Convert to PhotoImage for tkinter
                self.tk_image = ImageTk.PhotoImage(image)
                
                # Update the image label
                self.image_label.config(image=self.tk_image, text="")
                
                # Store the original image path for processing
                self.current_skin_image = file_path
                self.upload_status.config(text=f"Uploaded: {os.path.basename(file_path)}")
                
            except Exception as e:
                messagebox.showerror("Error", f"Could not open image: {str(e)}")
    
    def analyze_skin_image(self):
        """Analyze the uploaded skin image"""
        if not hasattr(self, 'current_skin_image'):
            messagebox.showinfo("No Image", "Please upload an image first.")
            return
        
        # Clear previous results
        self.skin_tree.delete(*self.skin_tree.get_children())
        
        try:
            # In a real implementation, this would use a trained model
            # For demonstration, we'll simulate analysis with random results
            
            # Simulate processing time
            self.image_label.config(text="Analyzing...")
            self.root.update()
            
            # Simulate model prediction (replace with actual model in real implementation)
            predictions = self.simulate_skin_prediction()
            
            # Display results
            for disease, confidence in predictions:
                self.skin_tree.insert("", tk.END, values=(disease, f"{confidence:.1f}%"))
            
            self.image_label.config(text="")
            
            # Store the predictions for medicine recommendations
            self.skin_predictions = predictions
            
        except Exception as e:
            messagebox.showerror("Analysis Error", f"Could not analyze image: {str(e)}")
    
    def simulate_skin_prediction(self):
        """Simulate skin disease prediction (replace with actual model in real implementation)"""
        # This is a simulation - in a real implementation, you would use a trained model
        # like a CNN trained on skin disease images
        
        # Select 3-5 random diseases with confidence scores
        num_predictions = random.randint(3, 5)
        selected_diseases = random.sample(self.skin_classes, num_predictions)
        
        # Generate confidence scores that add up to ~100%
        confidences = [random.uniform(20, 60) for _ in range(num_predictions)]
        total = sum(confidences)
        confidences = [c/total*100 for c in confidences]
        
        # Sort by confidence (highest first)
        predictions = list(zip(selected_diseases, confidences))
        predictions.sort(key=lambda x: x[1], reverse=True)
        
        return predictions
    
    def show_skin_medicine(self):
        """Show medicine recommendations for the selected skin disease"""
        selection = self.skin_tree.selection()
        if not selection:
            messagebox.showinfo("Selection Needed", "Please select a condition from the analysis results.")
            return
        
        # Get the selected disease
        item = self.skin_tree.item(selection[0])
        disease = item["values"][0]
        
        # Show medicine recommendations
        self.show_medicine_recommendations(disease)
        
        # Switch to medicine tab
        self.notebook.select(2)
    
    def build_symptoms_tab(self):
        # Symptoms selection panel
        symptoms_card = ttk.Frame(self.symptoms_tab, style='Card.TFrame')
        symptoms_card.pack(fill=tk.BOTH, expand=True)
        
        # Add padding inside the card
        symptoms_inner = tk.Frame(symptoms_card, bg="white", padx=12, pady=12)
        symptoms_inner.pack(fill=tk.BOTH, expand=True)
        
        symptoms_title = ttk.Label(symptoms_inner, text="Symptom Input Panel", style='Subtitle.TLabel')
        symptoms_title.pack(anchor=tk.W, pady=(0, 8))
        
        symptoms_label = tk.Label(symptoms_inner, text="Select your Symptoms:", 
                                 font=("Arial", 10), bg="white")
        symptoms_label.pack(anchor=tk.W, pady=(0, 5))
        
        # Create search functionality for symptoms
        search_frame = tk.Frame(symptoms_inner, bg="white")
        search_frame.pack(fill=tk.X, pady=(0, 8))
        
        tk.Label(search_frame, text="Search:", bg="white", font=("Arial", 9)).pack(side=tk.LEFT)
        self.search_var = tk.StringVar()
        search_entry = tk.Entry(search_frame, textvariable=self.search_var, width=25)
        search_entry.pack(side=tk.LEFT, padx=5)
        search_entry.bind("<KeyRelease>", self.filter_symptoms)
        
        # Create a frame for symptoms list with multiple columns
        symptoms_list_frame = tk.Frame(symptoms_inner, bg="white")
        symptoms_list_frame.pack(fill=tk.BOTH, expand=True, pady=5)
        
        # Create a canvas and scrollbar for symptoms list (horizontal layout)
        canvas = tk.Canvas(symptoms_list_frame, bg="white", height=180)
        scrollbar = ttk.Scrollbar(symptoms_list_frame, orient=tk.VERTICAL, command=canvas.yview)
        self.scrollable_frame = tk.Frame(canvas, bg="white")
        
        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((1,1), window=self.scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        # Symptoms checkboxes in a grid
        self.symptom_vars = {}
        self.all_symptom_widgets = []
        self.create_symptom_checkboxes()
        
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Selected symptoms display
        selected_frame = tk.Frame(symptoms_inner, bg="white")
        selected_frame.pack(fill=tk.X, pady=8)
        
        tk.Label(selected_frame, text="Selected Symptoms:", font=("Arial", 9, "bold"),
                bg="white").pack(anchor=tk.W)
        
        self.selected_display = tk.Label(selected_frame, text="None", font=("Arial", 8),
                                        bg="#f9f9f9", relief=tk.SUNKEN, width=50, height=2,
                                        anchor=tk.NW, justify=tk.LEFT, wraplength=350)
        self.selected_display.pack(fill=tk.X, pady=4)
        
        # Buttons frame
        button_frame = tk.Frame(symptoms_inner, bg="white")
        button_frame.pack(pady=8)
        
        predict_btn = ttk.Button(button_frame, text="Analyze Symptoms", style='Action.TButton',
                                command=self.predict_disease)
        predict_btn.pack(side=tk.LEFT, padx=4)
        
        clear_btn = ttk.Button(button_frame, text="Clear Selection", 
                              command=self.clear_selection)
        clear_btn.pack(side=tk.LEFT, padx=4)
        
        export_btn = ttk.Button(button_frame, text="Export Report", 
                               command=self.export_current_report)
        export_btn.pack(side=tk.LEFT, padx=4)
        
    def create_symptom_checkboxes(self):
        """Create symptom checkboxes in the scrollable frame"""
        # Clear any existing widgets
        for widget in self.scrollable_frame.winfo_children():
            widget.destroy()
        
        self.symptom_vars = {}
        self.all_symptom_widgets = []
        
        # Filter symptoms if search term exists
        search_term = self.search_var.get().lower()
        if search_term:
            filtered_symptoms = [s for s in self.symptoms_list if search_term in s.lower()]
        else:
            filtered_symptoms = self.symptoms_list
        
        # Create checkboxes for filtered symptoms in 5 columns for better horizontal layout
        num_columns = 5
        for i, symptom in enumerate(filtered_symptoms):
            var = tk.BooleanVar()
            self.symptom_vars[symptom] = var
            cb = tk.Checkbutton(self.scrollable_frame, text=symptom.title(), variable=var,
                               bg="white", font=("Arial", 8), anchor=tk.W,
                               command=self.update_selected_symptoms)
            cb.grid(row=i//num_columns, column=i%num_columns, sticky=tk.W, padx=4, pady=1)
            self.all_symptom_widgets.append(cb)
    
    def filter_symptoms(self, event):
        """Filter symptoms based on search term"""
        self.create_symptom_checkboxes()
        
    def build_results_tab(self):
        # Results frame
        results_card = ttk.Frame(self.results_tab, style='Card.TFrame')
        results_card.pack(fill=tk.BOTH, expand=True)
        
        results_inner = tk.Frame(results_card, bg="white", padx=12, pady=12)
        results_inner.pack(fill=tk.BOTH, expand=True)
        
        results_title = ttk.Label(results_inner, text="Disease Prediction", style='Subtitle.TLabel')
        results_title.pack(anchor=tk.W, pady=(0, 8))
        
        # Create a treeview for results with custom style
        tree_frame = tk.Frame(results_inner, bg="white")
        tree_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 8))
        
        columns = ("disease", "probability", "severity")
        self.results_tree = ttk.Treeview(tree_frame, columns=columns, show="headings", 
                                        height=5, style='Custom.Treeview')
        
        self.results_tree.heading("disease", text="Possible Condition")
        self.results_tree.heading("probability", text="Probability")
        self.results_tree.heading("severity", text="Severity Level")
        
        self.results_tree.column("disease", width=180, minwidth=140)
        self.results_tree.column("probability", width=90, minwidth=70)
        self.results_tree.column("severity", width=110, minwidth=90)
        
        # Add scrollbar to treeview
        tree_scroll = ttk.Scrollbar(tree_frame, orient=tk.VERTICAL, command=self.results_tree.yview)
        self.results_tree.configure(yscrollcommand=tree_scroll.set)
        
        self.results_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        tree_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Health tips frame
        tips_frame = tk.Frame(results_inner, bg="white")
        tips_frame.pack(fill=tk.BOTH, expand=True)
        
        tips_title = ttk.Label(tips_frame, text="Health Recommendations", style='Subtitle.TLabel')
        tips_title.pack(anchor=tk.W, pady=(0, 8))
        
        self.tips_text = tk.Text(tips_frame, font=("Arial", 9), wrap=tk.WORD, 
                                bg="#f9f9f9", relief=tk.SUNKEN, height=6)
        tips_scrollbar = ttk.Scrollbar(tips_frame, orient=tk.VERTICAL, command=self.tips_text.yview)
        self.tips_text.configure(yscrollcommand=tips_scrollbar.set)
        
        self.tips_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        tips_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Add some initial text to tips
        self.tips_text.insert(tk.END, "Your health recommendations will appear here after analysis.")
        self.tips_text.config(state=tk.DISABLED)
        
        # Nearby hospitals section
        nearby_frame = tk.Frame(results_inner, bg="white")
        nearby_frame.pack(fill=tk.BOTH, expand=True, pady=(10, 0))
        
        nearby_title = ttk.Label(nearby_frame, text="Nearby Hospitals", style='Subtitle.TLabel')
        nearby_title.pack(anchor=tk.W, pady=(0, 8))
        
        controls_frame = tk.Frame(nearby_frame, bg="white")
        controls_frame.pack(fill=tk.X, pady=(0, 8))
        
        tk.Label(controls_frame, text="Select City:", bg="white", font=("Arial", 9)).pack(side=tk.LEFT)
        self.city_var = tk.StringVar(value="Roorkee")
        city_combo = ttk.Combobox(controls_frame, textvariable=self.city_var, values=["Roorkee", "Haridwar"], state="readonly", width=12)
        city_combo.pack(side=tk.LEFT, padx=6)
        
        find_btn = ttk.Button(controls_frame, text="Find Hospitals", style='Action.TButton', command=self.find_hospitals)
        find_btn.pack(side=tk.LEFT, padx=8)
        
        # Treeview for nearby results
        nearby_tree_frame = tk.Frame(nearby_frame, bg="white")
        nearby_tree_frame.pack(fill=tk.BOTH, expand=True)
        
        ncols = ("name", "address")
        self.nearby_tree = ttk.Treeview(nearby_tree_frame, columns=ncols, show="headings", height=6, style='Custom.Treeview')
        
        self.nearby_tree.heading("name", text="Hospital Name")
        self.nearby_tree.heading("address", text="Address")
        
        self.nearby_tree.column("name", width=220, minwidth=160)
        self.nearby_tree.column("address", width=350, minwidth=300)
        
        nearby_scroll = ttk.Scrollbar(nearby_tree_frame, orient=tk.VERTICAL, command=self.nearby_tree.yview)
        self.nearby_tree.configure(yscrollcommand=nearby_scroll.set)
        
        self.nearby_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        nearby_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Configure tag colors for results tree
        self.results_tree.tag_configure('high', background='#ffcccc')
        self.results_tree.tag_configure('medium', background='#fff0cc')

    def build_medicine_tab(self):
        # Medicine recommendations frame
        medicine_card = ttk.Frame(self.medicine_tab, style='Card.TFrame')
        medicine_card.pack(fill=tk.BOTH, expand=True)
        
        medicine_inner = tk.Frame(medicine_card, bg="white", padx=12, pady=12)
        medicine_inner.pack(fill=tk.BOTH, expand=True)
        
        medicine_title = ttk.Label(medicine_inner, text="Medicine Recommendations", style='Subtitle.TLabel')
        medicine_title.pack(anchor=tk.W, pady=(0, 8))
        
        # Age group info
        age_frame = tk.Frame(medicine_inner, bg="white")
        age_frame.pack(fill=tk.X, pady=(0, 8))
        
        if self.current_user:
            profile = self.user_data[self.current_user]["profile"]
            age = int(profile["age"])
            age_group = "child" if age < 18 else "senior" if age > 60 else "adult"
            age_text = f"Age: {age} years | Recommendations for: {age_group.capitalize()}"
            tk.Label(age_frame, text=age_text, font=("Arial", 9, "bold"), 
                    bg="white", fg="#2c7fb8").pack(anchor=tk.W)
        
        # Create a treeview for medicine with custom style
        medicine_tree_frame = tk.Frame(medicine_inner, bg="white")
        medicine_tree_frame.pack(fill=tk.BOTH, expand=True)
        
        columns = ("medicine", "dosage", "purpose")
        self.medicine_tree = ttk.Treeview(medicine_tree_frame, columns=columns, show="headings", 
                                         height=10, style='Custom.Treeview')
        
        self.medicine_tree.heading("medicine", text="Medicine Name")
        self.medicine_tree.heading("dosage", text="Dosage")
        self.medicine_tree.heading("purpose", text="Purpose")
        
        self.medicine_tree.column("medicine", width=220, minwidth=180)
        self.medicine_tree.column("dosage", width=180, minwidth=140)
        self.medicine_tree.column("purpose", width=270, minwidth=230)
        
        # Add scrollbar to treeview
        medicine_tree_scroll = ttk.Scrollbar(medicine_tree_frame, orient=tk.VERTICAL, command=self.medicine_tree.yview)
        self.medicine_tree.configure(yscrollcommand=medicine_tree_scroll.set)
        
        self.medicine_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        medicine_tree_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Add warning label
        warning_label = tk.Label(medicine_inner, 
                                text="⚠️ Important: Always consult a doctor before taking any medication. Do not self-medicate without professional advice.",
                                font=("Arial", 8, "bold"), fg="red", bg="white", wraplength=700)
        warning_label.pack(pady=8)
        
    def build_history_tab(self):
        """Build the health history tab"""
        history_card = ttk.Frame(self.history_tab, style='Card.TFrame')
        history_card.pack(fill=tk.BOTH, expand=True)
        
        history_inner = tk.Frame(history_card, bg="white", padx=12, pady=12)
        history_inner.pack(fill=tk.BOTH, expand=True)
        
        history_title = ttk.Label(history_inner, text="Health Assessment History", style='Subtitle.TLabel')
        history_title.pack(anchor=tk.W, pady=(0, 8))
        
        # Create a treeview for history with custom style
        history_tree_frame = tk.Frame(history_inner, bg="white")
        history_tree_frame.pack(fill=tk.BOTH, expand=True)
        
        columns = ("date", "symptoms", "diagnosis", "severity")
        self.history_tree = ttk.Treeview(history_tree_frame, columns=columns, show="headings", 
                                        height=12, style='Custom.Treeview')
        
        self.history_tree.heading("date", text="Date & Time")
        self.history_tree.heading("symptoms", text="Symptoms")
        self.history_tree.heading("diagnosis", text="Diagnosis")
        self.history_tree.heading("severity", text="Severity")
        
        self.history_tree.column("date", width=150, minwidth=120)
        self.history_tree.column("symptoms", width=250, minwidth=200)
        self.history_tree.column("diagnosis", width=180, minwidth=150)
        self.history_tree.column("severity", width=100, minwidth=80)
        
        # Add scrollbar to treeview
        history_tree_scroll = ttk.Scrollbar(history_tree_frame, orient=tk.VERTICAL, command=self.history_tree.yview)
        self.history_tree.configure(yscrollcommand=history_tree_scroll.set)
        
        self.history_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        history_tree_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Configure tag colors for history tree
        self.history_tree.tag_configure('high', background='#ffcccc')
        self.history_tree.tag_configure('medium', background='#fff0cc')
        
        # Buttons frame
        button_frame = tk.Frame(history_inner, bg="white")
        button_frame.pack(pady=8)
        
        view_btn = ttk.Button(button_frame, text="View Details", style='Action.TButton',
                             command=self.view_history_details)
        view_btn.pack(side=tk.LEFT, padx=4)
        
        delete_btn = ttk.Button(button_frame, text="Delete Entry", 
                               command=self.delete_history_entry)
        delete_btn.pack(side=tk.LEFT, padx=4)
        
        export_btn = ttk.Button(button_frame, text="Export History", 
                               command=self.export_history)
        export_btn.pack(side=tk.LEFT, padx=4)
        
    def build_prevention_tab(self):
        """Build the prevention and care tab"""
        prevention_card = ttk.Frame(self.prevention_tab, style='Card.TFrame')
        prevention_card.pack(fill=tk.BOTH, expand=True)
        
        prevention_inner = tk.Frame(prevention_card, bg="white", padx=12, pady=12)
        prevention_inner.pack(fill=tk.BOTH, expand=True)
        
        prevention_title = ttk.Label(prevention_inner, text="Disease Prevention & Care", style='Subtitle.TLabel')
        prevention_title.pack(anchor=tk.W, pady=(0, 8))
        
        # Disease selection
        disease_frame = tk.Frame(prevention_inner, bg="white")
        disease_frame.pack(fill=tk.X, pady=(0, 8))
        
        tk.Label(disease_frame, text="Select Disease:", bg="white", font=("Arial", 9)).pack(side=tk.LEFT)
        self.prev_disease_var = tk.StringVar()
        disease_combo = ttk.Combobox(disease_frame, textvariable=self.prev_disease_var, 
                                    values=list(self.prevention_data.keys()), state="readonly", width=25)
        disease_combo.pack(side=tk.LEFT, padx=8)
        disease_combo.bind("<<ComboboxSelected>>", self.show_prevention_info)
        
        # Prevention and care text area
        text_frame = tk.Frame(prevention_inner, bg="white")
        text_frame.pack(fill=tk.BOTH, expand=True)
        
        # Prevention section
        prev_title = ttk.Label(text_frame, text="Prevention Measures", style='Subtitle.TLabel')
        prev_title.pack(anchor=tk.W, pady=(0, 8))
        
        self.prev_text = tk.Text(text_frame, font=("Arial", 9), wrap=tk.WORD, 
                                bg="#f9f9f9", relief=tk.SUNKEN, height=8)
        prev_scrollbar = ttk.Scrollbar(text_frame, orient=tk.VERTICAL, command=self.prev_text.yview)
        self.prev_text.configure(yscrollcommand=prev_scrollbar.set)
        
        self.prev_text.pack(fill=tk.BOTH, expand=True)
        prev_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Care section
        care_title = ttk.Label(text_frame, text="Treatment & Care", style='Subtitle.TLabel')
        care_title.pack(anchor=tk.W, pady=(10, 8))
        
        self.care_text = tk.Text(text_frame, font=("Arial", 9), wrap=tk.WORD, 
                                bg="#f9f9f9", relief=tk.SUNKEN, height=8)
        care_scrollbar = ttk.Scrollbar(text_frame, orient=tk.VERTICAL, command=self.care_text.yview)
        self.care_text.configure(yscrollcommand=care_scrollbar.set)
        
        self.care_text.pack(fill=tk.BOTH, expand=True)
        care_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Add initial text
        self.prev_text.insert(tk.END, "Select a disease to view prevention information.")
        self.prev_text.config(state=tk.DISABLED)
        
        self.care_text.insert(tk.END, "Select a disease to view treatment and care information.")
        self.care_text.config(state=tk.DISABLED)
        
    def build_chatbot_tab(self):
        """Build the AI Chatbot tab"""
        chatbot_card = ttk.Frame(self.chatbot_tab, style='Card.TFrame')
        chatbot_card.pack(fill=tk.BOTH, expand=True)
        
        chatbot_inner = tk.Frame(chatbot_card, bg="white", padx=12, pady=12)
        chatbot_inner.pack(fill=tk.BOTH, expand=True)
        
        chatbot_title = ttk.Label(chatbot_inner, text="AI Health Assistant ", style='Subtitle.TLabel')
        chatbot_title.pack(anchor=tk.W, pady=(0, 8))
        
        # Chat display area
        chat_frame = tk.Frame(chatbot_inner, bg="white")
        chat_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 8))
        
        # Create a frame for the chat display with scrollbar
        chat_display_frame = tk.Frame(chat_frame, bg="white")
        chat_display_frame.pack(fill=tk.BOTH, expand=True)
        
        self.chat_display = tk.Text(chat_display_frame, font=("Arial", 9), wrap=tk.WORD, 
                                   bg="#f9f9f9", relief=tk.SUNKEN, height=20)
        chat_scrollbar = ttk.Scrollbar(chat_display_frame, orient=tk.VERTICAL, command=self.chat_display.yview)
        self.chat_display.configure(yscrollcommand=chat_scrollbar.set)
        
        self.chat_display.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        chat_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Add welcome message
        self.chat_display.insert(tk.END, "Medison AI: Hello! I'm your healthcare assistant. How can I help you today?\n\n")
        self.chat_display.config(state=tk.DISABLED)
        
        # Input area
        input_frame = tk.Frame(chatbot_inner, bg="white")
        input_frame.pack(fill=tk.X, pady=(8, 0))
        
        self.chat_input = tk.Entry(input_frame, font=("Arial", 10))
        self.chat_input.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5))
        self.chat_input.bind("<Return>", lambda event: self.send_chat_message())
        
        send_btn = ttk.Button(input_frame, text="Send", style='Action.TButton',
                             command=self.send_chat_message)
        send_btn.pack(side=tk.RIGHT)
        
        # Clear chat button
        clear_btn = ttk.Button(chatbot_inner, text="Clear Conversation", 
                              command=self.clear_chat)
        clear_btn.pack(anchor=tk.E, pady=(8, 0))
        
    def send_chat_message(self):
        """Process and send user message to chatbot"""
        message = self.chat_input.get().strip()
        if not message:
            return
            
        # Add user message to chat
        self.chat_display.config(state=tk.NORMAL)
        self.chat_display.insert(tk.END, f"You: {message}\n\n")
        
        # Clear input field
        self.chat_input.delete(0, tk.END)
        
        # Generate and add bot response
        response = self.generate_chatbot_response(message)
        self.chat_display.insert(tk.END, f"Medison AI: {response}\n\n")
        
        # Scroll to bottom
        self.chat_display.see(tk.END)
        self.chat_display.config(state=tk.DISABLED)
    
    def generate_chatbot_response(self, message):
        """Generate a response to the user's message"""
        message_lower = message.lower()
        
        # Check for greetings
        if any(word in message_lower for word in ["hello", "hi", "hey", "greetings"]):
            return random.choice(self.chatbot_responses["greeting"])
        
        # Check for emergency keywords
        if any(word in message_lower for word in ["emergency", "urgent", "911", "help", "dying", "can't breathe", "chest pain"]):
            return random.choice(self.chatbot_responses["emergency"])
        
        # Check for symptom-related queries
        for symptom, response in self.chatbot_responses["symptoms"].items():
            if symptom in message_lower:
                return response
        
        # Check for condition-related queries
        for condition, response in self.chatbot_responses["conditions"].items():
            if condition in message_lower:
                return response
        
        # Check for prevention-related queries
        for prevention, response in self.chatbot_responses["prevention"].items():
            if prevention in message_lower:
                return response
        
        # Check for medication-related queries
        for medication, response in self.chatbot_responses["medication"].items():
            if medication in message_lower:
                return response
        
        # Check for skin-related queries
        for skin, response in self.chatbot_responses["skin"].items():
            if skin in message_lower:
                return response
        
        # Fallback response
        return random.choice(self.chatbot_responses["fallback"])
    
    def clear_chat(self):
        """Clear the chat conversation"""
        self.chat_display.config(state=tk.NORMAL)
        self.chat_display.delete(1.0, tk.END)
        self.chat_display.insert(tk.END, "Medison AI: Hello! I'm your healthcare assistant. How can I help you today?\n\n")
        self.chat_display.config(state=tk.DISABLED)
        
    def show_prevention_info(self, event):
        """Show prevention and care information for selected disease"""
        disease = self.prev_disease_var.get()
        if not disease or disease not in self.prevention_data:
            return
            
        # Enable text widgets for editing
        self.prev_text.config(state=tk.NORMAL)
        self.care_text.config(state=tk.NORMAL)
        
        # Clear previous content
        self.prev_text.delete(1.0, tk.END)
        self.care_text.delete(1.0, tk.END)
        
        # Add prevention information
        self.prev_text.insert(tk.END, f"Prevention measures for {disease}:\n\n", "bold")
        for i, measure in enumerate(self.prevention_data[disease]["prevention"], 1):
            self.prev_text.insert(tk.END, f"{i}. {measure}\n")
        
        # Add care information
        self.care_text.insert(tk.END, f"Treatment and care for {disease}:\n\n", "bold")
        for i, care in enumerate(self.prevention_data[disease]["cure"], 1):
            self.care_text.insert(tk.END, f"{i}. {care}\n")
        
        # Configure text tags
        self.prev_text.tag_configure("bold", font=("Arial", 9, "bold"))
        self.care_text.tag_configure("bold", font=("Arial", 9, "bold"))
        
        # Disable text widgets
        self.prev_text.config(state=tk.DISABLED)
        self.care_text.config(state=tk.DISABLED)
        
    def update_selected_symptoms(self):
        self.selected_symptoms = [symptom for symptom, var in self.symptom_vars.items() if var.get()]
        if self.selected_symptoms:
            # Format the text to wrap properly
            symptom_text = ", ".join([s.title() for s in self.selected_symptoms])
            self.selected_display.config(text=symptom_text)
        else:
            self.selected_display.config(text="None")
    
    def clear_selection(self):
        for var in self.symptom_vars.values():
            var.set(False)
        self.selected_symptoms = []
        self.selected_display.config(text="None")
        self.results_tree.delete(*self.results_tree.get_children())
        self.medicine_tree.delete(*self.medicine_tree.get_children())
        self.nearby_tree.delete(*self.nearby_tree.get_children())
        
        self.tips_text.config(state=tk.NORMAL)
        self.tips_text.delete(1.0, tk.END)
        self.tips_text.insert(tk.END, "Your health recommendations will appear here after analysis.")
        self.tips_text.config(state=tk.DISABLED)
    
    def predict_disease(self):
        if not self.current_user:
            messagebox.showwarning("User Profile Required", "Please create a user profile first.")
            self.create_user_profile()
            if not self.current_user:  # User cancelled
                return
                
        if not self.selected_symptoms:
            messagebox.showwarning("Input Error", "Please select at least one symptom.")
            return
        
        # Clear previous results
        self.results_tree.delete(*self.results_tree.get_children())
        self.medicine_tree.delete(*self.medicine_tree.get_children())
        self.nearby_tree.delete(*self.nearby_tree.get_children())
        
        # Switch to results tab
        self.notebook.select(1)
        
        # Generate basic predictions using symptom matching
        self.generate_basic_predictions()
        self.generate_health_tips(self.predictions)
        
        # Show medicine recommendations for the most likely condition
        if self.predictions:
            most_likely_disease = self.predictions[0][0]
            self.show_medicine_recommendations(most_likely_disease)
            
            # Save this assessment to history
            self.save_to_history(self.predictions)
            
            # Also find hospitals automatically
            try:
                self.find_hospitals()
            except Exception:
                pass
            
            # Ensure the results tab is visible
            self.notebook.select(1)
    
    def generate_basic_predictions(self):
        """Generate basic predictions using symptom matching"""
        self.predictions = []
        for disease, data in self.disease_data.items():
            symptom_matches = set(self.selected_symptoms) & set(data["symptoms"])
            if symptom_matches:
                # Calculate a "probability" based on symptom matches
                match_ratio = len(symptom_matches) / len(data["symptoms"])
                probability = min(95, match_ratio * 100 + random.uniform(0, 10))
                
                # Adjust probability based on number of selected symptoms
                probability *= min(1.0, len(symptom_matches) / max(1, len(self.selected_symptoms)))
                
                self.predictions.append((disease, probability, data["severity"]))
        
        # Sort by probability (highest first)
        self.predictions.sort(key=lambda x: x[1], reverse=True)
        
        # Display top 5 predictions
        for disease, prob, severity in self.predictions[:5]:
            # Color code based on severity
            tags = ()
            if severity == "High":
                tags = ('high',)
            elif severity == "Medium":
                tags = ('medium',)
                
            self.results_tree.insert("", tk.END, values=(disease, f"{prob:.1f}%", severity), tags=tags)
    
    def save_to_history(self, predictions):
        """Save the current assessment to user history"""
        if not predictions:
            return
            
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
        symptoms_str = ", ".join([s.title() for s in self.selected_symptoms])
        
        # Get the top prediction
        top_disease, top_prob, top_severity = predictions[0]
        
        # Create history entry
        history_entry = {
            "timestamp": timestamp,
            "symptoms": self.selected_symptoms,
            "diagnosis": top_disease,
            "probability": top_prob,
            "severity": top_severity,
            "all_predictions": predictions
        }
        
        # Add to user history
        self.user_data[self.current_user]["history"].append(history_entry)
        self.save_user_data()
        self.update_user_display()
    
    def show_medicine_recommendations(self, disease):
        # Clear previous medicine recommendations
        self.medicine_tree.delete(*self.medicine_tree.get_children())
        
        if disease in self.medicine_data:
            # Determine age group for appropriate recommendations
            if self.current_user:
                profile = self.user_data[self.current_user]["profile"]
                age = int(profile["age"])
                age_group = "child" if age < 18 else "senior" if age > 60 else "adult"
                
                # Show age-appropriate medicines
                if age_group in self.medicine_data[disease]:
                    for medicine in self.medicine_data[disease][age_group]:
                        self.medicine_tree.insert("", tk.END, values=(
                            medicine["name"], 
                            medicine["dosage"], 
                            medicine["purpose"]
                        ))
                else:
                    # Fallback to adult recommendations if specific age group not available
                    for medicine in self.medicine_data[disease]["adult"]:
                        self.medicine_tree.insert("", tk.END, values=(
                            medicine["name"], 
                            medicine["dosage"], 
                            medicine["purpose"]
                        ))
            else:
                # Default to adult recommendations if no user profile
                for medicine in self.medicine_data[disease]["adult"]:
                    self.medicine_tree.insert("", tk.END, values=(
                        medicine["name"], 
                        medicine["dosage"], 
                        medicine["purpose"]
                    ))
        else:
            # Show generic advice if no specific medicine data is available
            self.medicine_tree.insert("", tk.END, values=(
                "Consult a healthcare professional", 
                "Based on diagnosis", 
                "Professional medical advice needed"
            ))
            self.medicine_tree.insert("", tk.END, values=(
                "Over-the-counter pain relief", 
                "As directed on packaging", 
                "Symptom management"
            ))
            self.medicine_tree.insert("", tk.END, values=(
                "Rest and hydration", 
                "Adequate fluid intake", 
                "Support recovery"
            ))
        
        # Switch to medicine tab to show recommendations
        self.notebook.select(2)
    
    def generate_health_tips(self, predictions):
        self.tips_text.config(state=tk.NORMAL)
        self.tips_text.delete(1.0, tk.END)
        
        # Always add doctor consultation advice
        self.tips_text.insert(tk.END, "Important Medical Advice:\n", "bold")
        self.tips_text.insert(tk.END, "• Always consult with a healthcare professional for proper diagnosis and treatment\n")
        self.tips_text.insert(tk.END, "• Do not self-medicate without professional guidance\n")
        self.tips_text.insert(tk.END, "• Seek immediate medical attention for severe symptoms\n\n")
        
        # Add general tips
        self.tips_text.insert(tk.END, "General Health Tips:\n", "bold")
        for tip in self.health_tips["General"]:
            self.tips_text.insert(tk.END, f"• {tip}\n")
        
        self.tips_text.insert(tk.END, "\n")
        
        # Add tips based on specific symptoms
        symptom_tips_added = False
        for symptom in self.selected_symptoms:
            if symptom in self.health_tips:
                self.tips_text.insert(tk.END, f"For {symptom.title()}:\n", "bold")
                for tip in self.health_tips[symptom]:
                    self.tips_text.insert(tk.END, f"• {tip}\n")
                self.tips_text.insert(tk.END, "\n")
                symptom_tips_added = True
        
        # Add skin care tips if skin symptoms are present
        skin_symptoms = ["rash", "blisters", "itching", "redness", "swelling"]
        if any(symptom in skin_symptoms for symptom in self.selected_symptoms):
            self.tips_text.insert(tk.END, "Skin Care Tips:\n", "bold")
            for tip in self.health_tips["Skin Care"]:
                self.tips_text.insert(tk.END, f"• {tip}\n")
            self.tips_text.insert(tk.END, "\n")
        
        # Add severity-based advice
        if predictions and any(sev == "High" for _, _, sev in predictions):
            self.tips_text.insert(tk.END, "Urgent Medical Notice:\n", "bold")
            for tip in self.health_tips["High Severity"]:
                self.tips_text.insert(tk.END, f"• {tip}\n")
        
        # Add timestamp
        self.tips_text.insert(tk.END, f"\nAnalysis performed on: {datetime.now().strftime('%Y-%m-%d at %H:%M')}")
        
        # Configure text tags
        self.tips_text.tag_configure("bold", font=("Arial", 9, "bold"))
        
        self.tips_text.config(state=tk.DISABLED)

    def find_hospitals(self):
        """Find hospitals in the selected city"""
        # Clear previous hospital list
        self.nearby_tree.delete(*self.nearby_tree.get_children())
        
        city = self.city_var.get()
        
        if city in self.hospital_data:
            for hospital in self.hospital_data[city]:
                self.nearby_tree.insert("", tk.END, values=(
                    hospital["name"], 
                    hospital["address"]
                ))
        else:
            messagebox.showinfo("No Data", "No hospital data available for the selected city.")
    
    def export_current_report(self):
        """Export the current health assessment as a printable report"""
        if not hasattr(self, 'predictions') or not self.predictions:
            messagebox.showinfo("No Analysis", "Please analyze your symptoms first to generate a report.")
            return
            
        # Create file dialog
        filename = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
            title="Export Health Report"
        )
        
        if not filename:
            return
            
        try:
            with open(filename, 'w') as f:
                # Write user profile
                profile = self.user_data[self.current_user]["profile"]
                f.write(f"MEDISON AI - HEALTH ASSESSMENT REPORT\n")
                f.write("=" * 50 + "\n")
                f.write(f"Patient: {profile['name']}\n")
                f.write(f"Age: {profile['age']} | Gender: {profile['gender']}\n")
                f.write(f"Report Date: {datetime.now().strftime('%Y-%m-%d at %H:%M')}\n")
                f.write("=" * 50 + "\n\n")
                
                # Write symptoms
                f.write("SYMPTOMS REPORTED:\n")
                f.write("-" * 20 + "\n")
                for symptom in self.selected_symptoms:
                    f.write(f"• {symptom.title()}\n")
                f.write("\n")
                
                # Write diagnosis
                f.write("POSSIBLE CONDITIONS:\n")
                f.write("-" * 20 + "\n")
                for disease, prob, severity in self.predictions[:3]:  # Top 3 predictions
                    f.write(f"• {disease}: {prob:.1f}% probability ({severity} severity)\n")
                f.write("\n")
                
                # Write medicine recommendations
                f.write("RECOMMENDED MEDICATIONS:\n")
                f.write("-" * 25 + "\n")
                if self.predictions:
                    most_likely_disease = self.predictions[0][0]
                    if most_likely_disease in self.medicine_data:
                        profile = self.user_data[self.current_user]["profile"]
                        age = int(profile["age"])
                        age_group = "child" if age < 18 else "senior" if age > 60 else "adult"
                        
                        if age_group in self.medicine_data[most_likely_disease]:
                            for medicine in self.medicine_data[most_likely_disease][age_group]:
                                f.write(f"• {medicine['name']}: {medicine['dosage']} - {medicine['purpose']}\n")
                        else:
                            for medicine in self.medicine_data[most_likely_disease]["adult"]:
                                f.write(f"• {medicine['name']}: {medicine['dosage']} - {medicine['purpose']}\n")
                    else:
                        f.write("• Consult a healthcare professional for specific medication advice\n")
                        f.write("• Over-the-counter pain relief may help with symptoms\n")
                        f.write("• Rest and adequate hydration are important for recovery\n")
                f.write("\n")
                
                # Write health recommendations
                f.write("HEALTH RECOMMENDATIONS:\n")
                f.write("-" * 25 + "\n")
                f.write("• Always consult with a healthcare professional for proper diagnosis and treatment\n")
                f.write("• Do not self-medicate without professional guidance\n")
                f.write("• Seek immediate medical attention for severe symptoms\n")
                
                # Add specific tips based on symptoms
                for symptom in self.selected_symptoms:
                    if symptom in self.health_tips:
                        f.write(f"\nFor {symptom.title()}:\n")
                        for tip in self.health_tips[symptom]:
                            f.write(f"• {tip}\n")
                
                # Add skin care tips if skin symptoms are present
                skin_symptoms = ["rash", "blisters", "itching", "redness", "swelling"]
                if any(symptom in skin_symptoms for symptom in self.selected_symptoms):
                    f.write("\nSkin Care Tips:\n")
                    for tip in self.health_tips["Skin Care"]:
                        f.write(f"• {tip}\n")
                
                # Add severity-based advice
                if any(sev == "High" for _, _, sev in self.predictions):
                    f.write("\nURGENT MEDICAL NOTICE:\n")
                    for tip in self.health_tips["High Severity"]:
                        f.write(f"• {tip}\n")
                
                f.write("\n" + "=" * 50 + "\n")
                f.write("Disclaimer: This report is for informational purposes only and should not replace professional medical advice.\n")
                f.write("Always consult with a qualified healthcare provider for diagnosis and treatment.\n")
                    
            messagebox.showinfo("Success", f"Health report exported to {filename}")
        except Exception as e:
            messagebox.showerror("Export Error", f"Could not export report: {str(e)}")
    
    def view_history(self):
        """Switch to history tab and populate with user history"""
        if not self.current_user:
            messagebox.showwarning("No User", "Please create a user profile first.")
            self.create_user_profile()
            return
            
        # Switch to history tab
        self.notebook.select(3)
        
        # Clear existing history display
        self.history_tree.delete(*self.history_tree.get_children())
        
        # Get user history
        history = self.user_data[self.current_user]["history"]
        
        # Add history entries to treeview
        for entry in reversed(history):  # Show most recent first
            symptoms_str = ", ".join([s.title() for s in entry["symptoms"]]) if "symptoms" in entry else "N/A"
            diagnosis = entry.get("diagnosis", "N/A")
            severity = entry.get("severity", "N/A")
            
            # Color code based on severity
            tags = ()
            if severity == "High":
                tags = ('high',)
            elif severity == "Medium":
                tags = ('medium',)
                
            self.history_tree.insert("", tk.END, values=(
                entry["timestamp"],
                symptoms_str,
                diagnosis,
                severity
            ), tags=tags)
    
    def view_history_details(self):
        """View details of selected history entry"""
        selection = self.history_tree.selection()
        if not selection:
            messagebox.showinfo("Selection Needed", "Please select a history entry to view details.")
            return
            
        # Get the selected item
        item = self.history_tree.item(selection[0])
        timestamp = item["values"][0]
        
        # Find the corresponding history entry
        history = self.user_data[self.current_user]["history"]
        for entry in history:
            if entry["timestamp"] == timestamp:
                # Create a details dialog
                details = f"Date & Time: {entry['timestamp']}\n\n"
                
                if "symptoms" in entry:
                    details += f"Symptoms: {', '.join([s.title() for s in entry['symptoms']])}\n\n"
                
                if "diagnosis" in entry:
                    details += f"Primary Diagnosis: {entry['diagnosis']}"
                    if "probability" in entry:
                        details += f" ({entry['probability']:.1f}% probability)"
                    details += "\n"
                
                if "severity" in entry:
                    details += f"Severity: {entry['severity']}\n\n"
                
                if "all_predictions" in entry:
                    details += "All Predictions:\n"
                    for disease, prob, severity in entry["all_predictions"]:
                        details += f"  • {disease}: {prob:.1f}% ({severity})\n"
                
                messagebox.showinfo("Assessment Details", details)
                return
                
        messagebox.showerror("Error", "Could not find the selected history entry.")
    
    def delete_history_entry(self):
        """Delete selected history entry"""
        selection = self.history_tree.selection()
        if not selection:
            messagebox.showinfo("Selection Needed", "Please select a history entry to delete.")
            return
            
        # Confirm deletion
        if not messagebox.askyesno("Confirm Delete", "Are you sure you want to delete this history entry?"):
            return
            
        # Get the selected item
        item = self.history_tree.item(selection[0])
        timestamp = item["values"][0]
        
        # Find and remove the corresponding history entry
        history = self.user_data[self.current_user]["history"]
        for i, entry in enumerate(history):
            if entry["timestamp"] == timestamp:
                del history[i]
                self.save_user_data()
                self.update_user_display()
                self.view_history()  # Refresh the history view
                messagebox.showinfo("Success", "History entry deleted.")
                return
                
        messagebox.showerror("Error", "Could not find the selected history entry.")
    
    def export_history(self):
        """Export history to a text file"""
        if not self.user_data[self.current_user]["history"]:
            messagebox.showinfo("No History", "No history entries to export.")
            return
            
        # Create file dialog
        filename = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
            title="Export Health History"
        )
        
        if not filename:
            return
            
        try:
            with open(filename, 'w') as f:
                # Write user profile
                profile = self.user_data[self.current_user]["profile"]
                f.write(f"MEDISON AI - Health History Export\n")
                f.write(f"User: {profile['name']} | Age: {profile['age']} | Gender: {profile['gender']}\n")
                f.write(f"Export Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
                f.write("=" * 60 + "\n\n")
                
                # Write history entries
                history = self.user_data[self.current_user]["history"]
                for i, entry in enumerate(reversed(history)):  # Most recent first
                    f.write(f"ASSESSMENT #{i+1}\n")
                    f.write(f"Date & Time: {entry['timestamp']}\n")
                    
                    if "symptoms" in entry:
                        f.write(f"Symptoms: {', '.join([s.title() for s in entry['symptoms']])}\n")
                    
                    if "diagnosis" in entry:
                        f.write(f"Primary Diagnosis: {entry['diagnosis']}")
                        if "probability" in entry:
                            f.write(f" ({entry['probability']:.1f}% probability)")
                        f.write("\n")
                    
                    if "severity" in entry:
                        f.write(f"Severity: {entry['severity']}\n")
                    
                    if "all_predictions" in entry:
                        f.write("All Predictions:\n")
                        for disease, prob, severity in entry["all_predictions"]:
                            f.write(f"  • {disease}: {prob:.1f}% ({severity})\n")
                    
                    f.write("\n" + "-" * 40 + "\n\n")
                    
            messagebox.showinfo("Success", f"History exported to {filename}")
        except Exception as e:
            messagebox.showerror("Export Error", f"Could not export history: {str(e)}")


class UserProfileDialog:
    """Dialog for creating a new user profile"""
    def __init__(self, parent):
        self.top = tk.Toplevel(parent)
        self.top.title("Create User Profile")
        self.top.geometry("400x250")
        self.top.resizable(False, False)
        self.top.transient(parent)
        self.top.grab_set()
        
        self.user_data = None
        
        # Center the dialog
        self.top.update_idletasks()
        x = parent.winfo_x() + (parent.winfo_width() - self.top.winfo_width()) // 2
        y = parent.winfo_y() + (parent.winfo_height() - self.top.winfo_height()) // 2
        self.top.geometry(f"+{x}+{y}")
        
        self.create_widgets()
    
    def create_widgets(self):
        main_frame = tk.Frame(self.top, padx=20, pady=20)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        tk.Label(main_frame, text="Create User Profile", font=("Arial", 14, "bold")).pack(pady=(0, 15))
        
        # Name field
        name_frame = tk.Frame(main_frame)
        name_frame.pack(fill=tk.X, pady=5)
        tk.Label(name_frame, text="Full Name:", width=12, anchor=tk.W).pack(side=tk.LEFT)
        self.name_var = tk.StringVar()
        name_entry = tk.Entry(name_frame, textvariable=self.name_var, width=30)
        name_entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
        
        # Age field
        age_frame = tk.Frame(main_frame)
        age_frame.pack(fill=tk.X, pady=5)
        tk.Label(age_frame, text="Age:", width=12, anchor=tk.W).pack(side=tk.LEFT)
        self.age_var = tk.StringVar()
        age_entry = tk.Entry(age_frame, textvariable=self.age_var, width=30)
        age_entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
        
        # Gender field
        gender_frame = tk.Frame(main_frame)
        gender_frame.pack(fill=tk.X, pady=5)
        tk.Label(gender_frame, text="Gender:", width=12, anchor=tk.W).pack(side=tk.LEFT)
        self.gender_var = tk.StringVar(value="Male")
        gender_combo = ttk.Combobox(gender_frame, textvariable=self.gender_var, 
                                   values=["Male", "Female", "Other"], state="readonly", width=28)
        gender_combo.pack(side=tk.LEFT, fill=tk.X, expand=True)
        
        # Button frame
        button_frame = tk.Frame(main_frame)
        button_frame.pack(fill=tk.X, pady=15)
        
        ttk.Button(button_frame, text="Cancel", command=self.cancel).pack(side=tk.RIGHT, padx=5)
        ttk.Button(button_frame, text="Create", command=self.create).pack(side=tk.RIGHT)
        
        # Set focus to name field
        name_entry.focus()
    
    def cancel(self):
        self.top.destroy()
    
    def create(self):
        name = self.name_var.get().strip()
        age = self.age_var.get().strip()
        gender = self.gender_var.get()
        
        if not name:
            messagebox.showerror("Input Error", "Please enter your name.")
            return
            
        if not age or not age.isdigit() or int(age) <= 0 or int(age) > 120:
            messagebox.showerror("Input Error", "Please enter a valid age (1-120).")
            return
            
        self.user_data = {
            "name": name,
            "age": age,
            "gender": gender                         
        }
        
        self.top.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = MedisonAI(root)
    root.mainloop()