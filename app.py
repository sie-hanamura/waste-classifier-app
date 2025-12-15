"""
Smart Waste Classification Desktop App - UPDATED MODEL VERSION
Real-time waste classification with visual feedback
"""

import cv2
import numpy as np
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import ttk, messagebox
import tensorflow as tf
from datetime import datetime
import json
import os

# Configuration - NEW MODEL (91.62% ACCURACY!)
MODEL_PATH = r'C:\Users\Sie\Documents\waste-classifier-app\ph_waste_model.h5'
CLASS_MAPPING_PATH = 'class_mapping.json'

# Bin information
BIN_INFO = {
    'plastic': {
        'name': 'Blue Bin',
        'icon': '♻️',
        'color': '#2196F3',
        'description': 'Recyclable Plastic'
    },
    'paper': {
        'name': 'Yellow Bin',
        'icon': '📄',
        'color': '#FFC107',
        'description': 'Recyclable Paper'
    },
    'metal': {
        'name': 'Green Bin',
        'icon': '🥫',
        'color': '#4CAF50',
        'description': 'Recyclable Metal'
    },
    'glass': {
        'name': 'Red Bin',
        'icon': '🍾',
        'color': '#F44336',
        'description': 'Recyclable Glass'
    },
    'organic': {
        'name': 'Brown Bin',
        'icon': '🍂',
        'color': '#795548',
        'description': 'Compostable Waste'
    }
}

class WasteClassifierApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Smart Waste Classification System")
        self.root.geometry("1450x850")
        self.root.configure(bg='#f0f0f0')
        
        # Load model
        print("Loading model...")
        try:
            self.model = tf.keras.models.load_model(MODEL_PATH)
            print("✅ Model loaded successfully!")
            print(f"Model input shape: {self.model.input_shape}")
            print(f"Model output shape: {self.model.output_shape}")
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            raise
        
        # Load class mapping
        try:
            with open(CLASS_MAPPING_PATH, 'r') as f:
                self.class_mapping = json.load(f)
            self.class_names = [self.class_mapping[str(i)] for i in range(5)]
        except FileNotFoundError:
            # If mapping file doesn't exist, use default order
            print("⚠️ class_mapping.json not found, using default order")
            self.class_names = ['glass', 'metal', 'organic', 'paper', 'plastic']
        
        print(f"Classes: {self.class_names}")
        
        # Initialize webcam
        self.cap = None
        self.camera_running = False
        
        # Current prediction for display
        self.current_prediction = None
        
        # Statistics
        self.stats = {cat: 0 for cat in self.class_names}

        # Feedback tracking - NEW
        self.last_cropped_image = None
        self.last_prediction = None
        self.feedback_correct = 0
        self.feedback_wrong = 0
        self.feedback_log_path = 'feedback_log.csv'
        self.feedback_images_dir = 'feedback_images'

        # Create feedback directory if it doesn't exist
        if not os.path.exists(self.feedback_images_dir):
            os.makedirs(self.feedback_images_dir)
            print(f"✅ Created feedback directory: {self.feedback_images_dir}")

        # Build GUI
        self.build_gui()

        # Start camera
        self.start_camera()
    
    def build_gui(self):
        """Build the user interface"""
        
        # Header
        header = tk.Frame(self.root, bg='#667eea', height=80)
        header.pack(fill=tk.X)
        
        title = tk.Label(
            header,
            text="🗑️ Smart Waste Classification System",
            font=('Arial', 24, 'bold'),
            bg='#667eea',
            fg='white'
        )
        title.pack(pady=20)
        
        # Main content area
        main_frame = tk.Frame(self.root, bg='#f0f0f0')
        main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Left side - Camera
        left_frame = tk.Frame(main_frame, bg='white', relief=tk.RAISED, bd=2)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        
        camera_label = tk.Label(left_frame, text="Camera Feed", font=('Arial', 14, 'bold'), bg='white')
        camera_label.pack(pady=10)
        
        # Instructions
        instructions = tk.Label(
            left_frame,
            text="📸 Hold item 30-50cm from camera\n🎯 Place item in the GREEN BOX",
            font=('Arial', 10),
            bg='#fffacd',
            fg='#333',
            relief=tk.SOLID,
            bd=1
        )
        instructions.pack(pady=5)
        
        self.video_label = tk.Label(left_frame, bg='black')
        self.video_label.pack(padx=10, pady=10)
        
        # Classify button
        self.classify_btn = tk.Button(
            left_frame,
            text="📸 CLASSIFY WASTE",
            font=('Arial', 16, 'bold'),
            bg='#4CAF50',
            fg='white',
            command=self.classify_frame,
            cursor='hand2',
            relief=tk.RAISED,
            bd=4,
            height=2
        )
        self.classify_btn.pack(pady=15)
        
        # Tip label
        tip_label = tk.Label(
            left_frame,
            text="💡 Tip: Good lighting helps accuracy!",
            font=('Arial', 9, 'italic'),
            bg='white',
            fg='#666'
        )
        tip_label.pack()
        
        # Right side - Results
        right_frame = tk.Frame(main_frame, bg='white', relief=tk.RAISED, bd=2)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        # Results section
        results_label = tk.Label(right_frame, text="Classification Result", font=('Arial', 14, 'bold'), bg='white')
        results_label.pack(pady=10)
        
        self.result_frame = tk.Frame(right_frame, bg='white')
        self.result_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        
        self.result_text = tk.Label(
            self.result_frame,
            text="Hold waste item in the GREEN BOX\nand click CLASSIFY WASTE",
            font=('Arial', 12),
            bg='white',
            fg='#666',
            justify=tk.CENTER
        )
        self.result_text.pack(pady=50)
        
        # Statistics section
        stats_label = tk.Label(right_frame, text="Today's Statistics", font=('Arial', 14, 'bold'), bg='white')
        stats_label.pack(pady=10)
        
        self.stats_frame = tk.Frame(right_frame, bg='white')
        self.stats_frame.pack(fill=tk.X, padx=20, pady=10)
        
        self.update_stats_display()
    
    def start_camera(self):
        """Start webcam"""
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.camera_running = True
        self.update_camera()
    
    def update_camera(self):
        """Update camera feed with detection box"""
        if self.camera_running:
            ret, frame = self.cap.read()
            if ret:
                # Draw detection box (center region)
                h, w = frame.shape[:2]
                
                # Calculate box dimensions (center 50% of frame)
                box_w = int(w * 0.5)
                box_h = int(h * 0.5)
                x1 = (w - box_w) // 2
                y1 = (h - box_h) // 2
                x2 = x1 + box_w
                y2 = y1 + box_h
                
                # Draw green rectangle
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
                
                # Add text
                cv2.putText(frame, "Place item here", (x1 + 10, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                # If we have a current prediction, show it
                if self.current_prediction:
                    pred_class, confidence = self.current_prediction
                    color = BIN_INFO[pred_class]['color']
                    
                    # Convert hex to BGR
                    color_bgr = tuple(int(color[i:i+2], 16) for i in (5, 3, 1))
                    
                    text = f"{pred_class.upper()}: {confidence:.1f}%"
                    cv2.putText(frame, text, (10, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 1, color_bgr, 2)
                
                # Resize for display
                frame = cv2.resize(frame, (640, 480))
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Convert to PhotoImage
                img = Image.fromarray(frame)
                imgtk = ImageTk.PhotoImage(image=img)
                
                self.video_label.imgtk = imgtk
                self.video_label.configure(image=imgtk)
            
            # Schedule next update
            self.root.after(10, self.update_camera)
    
    def classify_frame(self):
        """Capture and classify current frame - focus on center box"""
        if not self.camera_running:
            return
        
        # Capture frame
        ret, frame = self.cap.read()
        if not ret:
            return
        
        # Extract center region (where the box is)
        h, w = frame.shape[:2]
        box_w = int(w * 0.5)
        box_h = int(h * 0.5)
        x1 = (w - box_w) // 2
        y1 = (h - box_h) // 2
        x2 = x1 + box_w
        y2 = y1 + box_h
        
        # Crop to box region
        cropped = frame[y1:y2, x1:x2]

        # Store cropped image for feedback - NEW
        self.last_cropped_image = cropped.copy()

        # Preprocess - match model's expected input
        img = cv2.resize(cropped, (224, 224))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_array = np.array(img, dtype=np.float32) / 255.0

        # Add batch dimension
        img_array = np.expand_dims(img_array, axis=0)

        # Predict
        try:
            predictions = self.model.predict(img_array, verbose=0)[0]
            pred_idx = np.argmax(predictions)
            pred_class = self.class_names[pred_idx]
            confidence = predictions[pred_idx] * 100

            # Store prediction data for feedback - NEW
            self.last_prediction = {
                'class': pred_class,
                'confidence': confidence,
                'timestamp': datetime.now()
            }

            # Store current prediction for overlay
            self.current_prediction = (pred_class, confidence)

            # Update statistics
            self.stats[pred_class] += 1

            # Display result
            self.display_result(pred_class, confidence, predictions)
            self.update_stats_display()

            print(f"Prediction: {pred_class} ({confidence:.2f}%)")

        except Exception as e:
            print(f"Error during prediction: {e}")
            tk.messagebox.showerror("Error", f"Classification failed: {e}")
    
    def display_result(self, pred_class, confidence, all_preds):
        """Display classification result"""
        
        # Clear previous result
        for widget in self.result_frame.winfo_children():
            widget.destroy()
        
        # Get bin info
        bin_info = BIN_INFO[pred_class]
        
        # Confidence warning if low
        if confidence < 60:
            warning = tk.Label(
                self.result_frame,
                text="⚠️ Low Confidence - Try better lighting or closer distance",
                font=('Arial', 10, 'bold'),
                bg='#fff3cd',
                fg='#856404',
                relief=tk.SOLID,
                bd=1
            )
            warning.pack(pady=10, padx=10, fill=tk.X)
        
        # Waste type
        waste_label = tk.Label(
            self.result_frame,
            text=f"{bin_info['icon']} {pred_class.upper()}",
            font=('Arial', 28, 'bold'),
            bg='white',
            fg='#333'
        )
        waste_label.pack(pady=20)
        
        # Confidence
        conf_color = '#4CAF50' if confidence > 80 else '#FFC107' if confidence > 60 else '#F44336'
        conf_label = tk.Label(
            self.result_frame,
            text=f"Confidence: {confidence:.1f}%",
            font=('Arial', 16),
            bg='white',
            fg=conf_color
        )
        conf_label.pack()
        
        # Arrow
        arrow_label = tk.Label(
            self.result_frame,
            text="⬇",
            font=('Arial', 24),
            bg='white'
        )
        arrow_label.pack(pady=5)

        # Bin assignment
        bin_frame = tk.Frame(
            self.result_frame,
            bg=bin_info['color'],
            relief=tk.RAISED,
            bd=3
        )
        bin_frame.pack(pady=8, ipadx=20, ipady=15)
        
        bin_label = tk.Label(
            bin_frame,
            text=f"Dispose in:\n{bin_info['name']}",
            font=('Arial', 18, 'bold'),
            bg=bin_info['color'],
            fg='white'
        )
        bin_label.pack()

        # All predictions
        pred_frame = tk.Frame(self.result_frame, bg='#f5f5f5')
        pred_frame.pack(fill=tk.X, pady=12, padx=20)
        
        tk.Label(
            pred_frame,
            text="Confidence Breakdown:",
            font=('Arial', 10, 'bold'),
            bg='#f5f5f5'
        ).pack(anchor=tk.W, padx=10, pady=5)
        
        # Sort by confidence
        sorted_preds = sorted(zip(self.class_names, all_preds), key=lambda x: x[1], reverse=True)
        
        for cat, prob in sorted_preds:
            cat_frame = tk.Frame(pred_frame, bg='#f5f5f5')
            cat_frame.pack(fill=tk.X, padx=10, pady=2)
            
            tk.Label(
                cat_frame,
                text=f"{cat}:",
                font=('Arial', 9),
                bg='#f5f5f5',
                width=10,
                anchor=tk.W
            ).pack(side=tk.LEFT)
            
            progress_color = BIN_INFO[cat]['color'] if cat == pred_class else 'lightgray'
            
            canvas = tk.Canvas(cat_frame, width=200, height=20, bg='#f5f5f5', highlightthickness=0)
            canvas.pack(side=tk.LEFT, padx=5)
            canvas.create_rectangle(0, 0, prob * 200, 20, fill=progress_color, outline='')
            
            tk.Label(
                cat_frame,
                text=f"{prob * 100:.1f}%",
                font=('Arial', 9, 'bold'),
                bg='#f5f5f5'
            ).pack(side=tk.LEFT)

        # Feedback section - SUBTLE & OPTIONAL - NEW
        # Add separator line
        separator = tk.Frame(self.result_frame, height=1, bg='#e0e0e0')
        separator.pack(fill=tk.X, pady=(15, 8), padx=20)

        # Feedback container
        feedback_container = tk.Frame(self.result_frame, bg='white')
        feedback_container.pack(pady=(0, 5))

        # Small, subtle text
        tk.Label(
            feedback_container,
            text="Help improve accuracy (optional)",
            font=('Arial', 9, 'italic'),
            bg='white',
            fg='#aaaaaa'
        ).pack(pady=(0, 5))

        # Subtle button container
        buttons_container = tk.Frame(feedback_container, bg='white')
        buttons_container.pack()

        # Subtle "Correct" button
        correct_btn = tk.Button(
            buttons_container,
            text="✓ Correct",
            font=('Arial', 10),
            bg='white',
            fg='#999999',
            command=self.on_feedback_correct,
            cursor='hand2',
            relief=tk.FLAT,
            bd=1,
            padx=10,
            pady=5,
            highlightthickness=1,
            highlightbackground='#dddddd',
            highlightcolor='#cccccc',
            activebackground='#f5f5f5',
            activeforeground='#666666'
        )
        correct_btn.pack(side=tk.LEFT, padx=3)

        # Subtle "Wrong" button
        wrong_btn = tk.Button(
            buttons_container,
            text="✗ Wrong",
            font=('Arial', 10),
            bg='white',
            fg='#999999',
            command=self.on_feedback_wrong,
            cursor='hand2',
            relief=tk.FLAT,
            bd=1,
            padx=10,
            pady=5,
            highlightthickness=1,
            highlightbackground='#dddddd',
            highlightcolor='#cccccc',
            activebackground='#f5f5f5',
            activeforeground='#666666'
        )
        wrong_btn.pack(side=tk.LEFT, padx=3)
    
    def update_stats_display(self):
        """Update statistics display"""

        # Clear previous stats
        for widget in self.stats_frame.winfo_children():
            widget.destroy()

        # Feedback statistics - NEW
        total_feedback = self.feedback_correct + self.feedback_wrong
        if total_feedback > 0:
            feedback_stat = tk.Frame(self.stats_frame, bg='#e3f2fd', relief=tk.RAISED, bd=2)
            feedback_stat.pack(fill=tk.X, pady=5, padx=5)

            tk.Label(
                feedback_stat,
                text=f"📝 User Feedback:",
                font=('Arial', 10, 'bold'),
                bg='#e3f2fd',
                fg='#1976d2',
                width=15,
                anchor=tk.W
            ).pack(side=tk.LEFT, padx=10, pady=5)

            tk.Label(
                feedback_stat,
                text=f"{self.feedback_correct} correct, {self.feedback_wrong} corrections",
                font=('Arial', 10),
                bg='#e3f2fd',
                fg='#1976d2'
            ).pack(side=tk.RIGHT, padx=10, pady=5)

            # Separator
            separator = tk.Frame(self.stats_frame, height=2, bg='#ddd')
            separator.pack(fill=tk.X, pady=10)

        total = sum(self.stats.values())

        for category in self.class_names:
            count = self.stats[category]
            
            stat_item = tk.Frame(self.stats_frame, bg='white')
            stat_item.pack(fill=tk.X, pady=5)
            
            tk.Label(
                stat_item,
                text=f"{BIN_INFO[category]['icon']} {category.capitalize()}:",
                font=('Arial', 10),
                bg='white',
                width=15,
                anchor=tk.W
            ).pack(side=tk.LEFT)
            
            tk.Label(
                stat_item,
                text=str(count),
                font=('Arial', 10, 'bold'),
                bg='white',
                fg=BIN_INFO[category]['color']
            ).pack(side=tk.RIGHT)
        
        # Total
        total_frame = tk.Frame(self.stats_frame, bg='#f0f0f0', relief=tk.RAISED, bd=2)
        total_frame.pack(fill=tk.X, pady=10, padx=5)
        
        tk.Label(
            total_frame,
            text="Total Items:",
            font=('Arial', 11, 'bold'),
            bg='#f0f0f0'
        ).pack(side=tk.LEFT, padx=10, pady=5)
        
        tk.Label(
            total_frame,
            text=str(total),
            font=('Arial', 11, 'bold'),
            bg='#f0f0f0',
            fg='#667eea'
        ).pack(side=tk.RIGHT, padx=10, pady=5)
    
    def on_feedback_correct(self):
        """Handle 'Correct' feedback - NEW"""
        if not self.last_prediction:
            return

        pred_class = self.last_prediction['class']
        confidence = self.last_prediction['confidence']

        # Save feedback
        self.save_feedback(pred_class, pred_class, confidence, was_correct=True)

        # Update feedback stats
        self.feedback_correct += 1
        self.update_stats_display()

        # Show confirmation message
        tk.messagebox.showinfo("Feedback", "Thank you for confirming! 👍")

        print(f"✅ Feedback: Correct prediction for {pred_class}")

    def on_feedback_wrong(self):
        """Handle 'Wrong' feedback - show correction dialog - NEW"""
        if not self.last_prediction:
            return

        self.show_correction_dialog()

    def show_correction_dialog(self):
        """Show dialog for user to select correct category - NEW"""
        # Create popup dialog
        dialog = tk.Toplevel(self.root)
        dialog.title("Select Correct Category")
        dialog.geometry("400x350")
        dialog.configure(bg='white')
        dialog.transient(self.root)
        dialog.grab_set()

        # Center the dialog
        dialog.update_idletasks()
        x = (dialog.winfo_screenwidth() // 2) - (400 // 2)
        y = (dialog.winfo_screenheight() // 2) - (350 // 2)
        dialog.geometry(f"400x350+{x}+{y}")

        # Title
        tk.Label(
            dialog,
            text="What is the correct category?",
            font=('Arial', 14, 'bold'),
            bg='white',
            fg='#333'
        ).pack(pady=20)

        # Buttons for each category
        for category in self.class_names:
            bin_info = BIN_INFO[category]

            btn = tk.Button(
                dialog,
                text=f"{bin_info['icon']} {category.upper()}",
                font=('Arial', 13, 'bold'),
                bg=bin_info['color'],
                fg='white',
                command=lambda c=category: self.record_correction(c, dialog),
                cursor='hand2',
                relief=tk.RAISED,
                bd=3,
                width=25,
                height=2
            )
            btn.pack(pady=8)

    def record_correction(self, correct_class, dialog):
        """Record the user's correction - NEW"""
        if not self.last_prediction:
            dialog.destroy()
            return

        pred_class = self.last_prediction['class']
        confidence = self.last_prediction['confidence']

        # Save feedback with correction
        self.save_feedback(pred_class, correct_class, confidence, was_correct=False)

        # Update feedback stats
        self.feedback_wrong += 1
        self.update_stats_display()

        # Close dialog
        dialog.destroy()

        # Show confirmation
        tk.messagebox.showinfo(
            "Feedback Recorded",
            f"Feedback recorded! This helps improve the system.\n\n"
            f"Predicted: {pred_class.upper()}\n"
            f"Actual: {correct_class.upper()}"
        )

        print(f"📝 Feedback: Wrong prediction - {pred_class} -> {correct_class}")

    def save_feedback(self, predicted_class, actual_class, confidence, was_correct):
        """Save feedback to CSV and image file - NEW"""
        import csv

        try:
            # Generate timestamp and filename
            timestamp = datetime.now()
            timestamp_str = timestamp.strftime('%Y-%m-%d_%H-%M-%S')
            status_str = 'CORRECT' if was_correct else 'WRONG'
            image_filename = f"{timestamp_str}_{predicted_class}_{status_str}.jpg"
            image_path = os.path.join(self.feedback_images_dir, image_filename)

            # Save image if available
            if self.last_cropped_image is not None:
                cv2.imwrite(image_path, self.last_cropped_image)
                print(f"💾 Saved feedback image: {image_filename}")

            # Check if CSV exists to determine if we need headers
            file_exists = os.path.exists(self.feedback_log_path)

            # Append to CSV
            with open(self.feedback_log_path, 'a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)

                # Write header if new file
                if not file_exists:
                    writer.writerow([
                        'timestamp',
                        'predicted_class',
                        'actual_class',
                        'confidence',
                        'was_correct',
                        'image_filename'
                    ])
                    print(f"📄 Created feedback log: {self.feedback_log_path}")

                # Write feedback data
                writer.writerow([
                    timestamp.strftime('%Y-%m-%d %H:%M:%S'),
                    predicted_class,
                    actual_class,
                    f"{confidence:.2f}",
                    'yes' if was_correct else 'no',
                    image_filename
                ])

            print(f"✅ Feedback logged: {predicted_class} -> {actual_class} ({status_str})")

        except Exception as e:
            print(f"❌ Error saving feedback: {e}")
            tk.messagebox.showerror("Error", f"Failed to save feedback: {e}")

    def on_closing(self):
        """Cleanup when closing"""
        self.camera_running = False
        if self.cap:
            self.cap.release()
        self.root.destroy()

# Main
if __name__ == "__main__":
    root = tk.Tk()
    app = WasteClassifierApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()