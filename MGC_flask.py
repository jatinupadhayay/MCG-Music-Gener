from flask import Flask, render_template, request, flash
import smtplib
from flask_mysqldb import MySQL
from datetime import datetime
import tensorflow as tf
import keras
import librosa
import numpy as np
import math
import os
import tempfile
from werkzeug.utils import secure_filename
import subprocess
from pydub import AudioSegment

app = Flask(__name__)

# Configuration
app.config['MYSQL_HOST'] = "YOUR_HOST"
app.config['MYSQL_USER'] = "YOUR_USERNAME"
app.config['MYSQL_PASSWORD'] = "YOUR_PASSWORD"
app.config['MYSQL_DB'] = "YOUR_DB_NAME"
app.config['MYSQL_CURSORCLASS'] = "DictCursor"

# File upload configuration
app.config['SECRET_KEY'] = 'your-secret-key-here'
app.config['UPLOAD_FOLDER'] = tempfile.gettempdir()
app.config['ALLOWED_EXTENSIONS'] = {'wav', 'mp3', 'ogg', 'flac'}
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

mysql = MySQL(app)

# Load your model
model = keras.models.load_model("MusicGenre_CNN_79.73.h5")

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def convert_mp3_to_wav(mp3_path, wav_path):
    """Convert MP3 to WAV format"""
    try:
        # Convert using ffmpeg
        subprocess.call(['ffmpeg', '-i', mp3_path, wav_path, '-y'])
        
        # Trim audio to 30-60 seconds segment
        audio = AudioSegment.from_wav(wav_path)
        if len(audio) > 90000:  # If longer than 90 seconds
            t1 = 60 * 1000  # Start at 60 seconds
            t2 = 90 * 1000  # End at 90 seconds
            audio = audio[t1:t2]
        elif len(audio) > 30000:  # If longer than 30 seconds
            # Take first 30 seconds
            audio = audio[:30000]
        
        audio.export(wav_path, format="wav")
        return True
    except Exception as e:
        print(f"Error converting MP3: {e}")
        return False

def process_input(audio_file_path, track_duration=30):
    """Process audio file for genre prediction"""
    SAMPLE_RATE = 22050
    NUM_MFCC = 13
    N_FTT = 2048
    HOP_LENGTH = 512
    TRACK_DURATION = track_duration
    SAMPLES_PER_TRACK = SAMPLE_RATE * TRACK_DURATION
    NUM_SEGMENTS = 10

    samples_per_segment = int(SAMPLES_PER_TRACK / NUM_SEGMENTS)
    num_mfcc_vectors_per_segment = math.ceil(samples_per_segment / HOP_LENGTH)

    try:
        # Load audio file
        signal, sample_rate = librosa.load(audio_file_path, sr=SAMPLE_RATE)
        
        # If audio is shorter than expected, pad it
        if len(signal) < SAMPLES_PER_TRACK:
            padding = SAMPLES_PER_TRACK - len(signal)
            signal = np.pad(signal, (0, padding), mode='constant')
        
        mfcc_segments = []
        
        for d in range(NUM_SEGMENTS):
            # Calculate start and finish sample for current segment
            start = samples_per_segment * d
            finish = start + samples_per_segment
            
            # Ensure we don't exceed signal length
            if finish > len(signal):
                break
                
            # Extract MFCC features
            mfcc = librosa.feature.mfcc(
                y=signal[start:finish],
                sr=sample_rate,
                n_mfcc=NUM_MFCC,
                n_fft=N_FTT,
                hop_length=HOP_LENGTH
            )
            mfcc = mfcc.T
            
            # Ensure consistent shape
            if mfcc.shape[0] == num_mfcc_vectors_per_segment:
                mfcc_segments.append(mfcc)
        
        # Return the first valid segment or average of segments
        if mfcc_segments:
            return np.mean(mfcc_segments, axis=0)
        else:
            # Fallback: process entire audio
            mfcc = librosa.feature.mfcc(
                y=signal,
                sr=sample_rate,
                n_mfcc=NUM_MFCC,
                n_fft=N_FTT,
                hop_length=HOP_LENGTH
            )
            return mfcc.T[:num_mfcc_vectors_per_segment]
            
    except Exception as e:
        print(f"Error processing audio: {e}")
        raise

@app.route("/")
def homepage():
    title = "MGC"
    return render_template('homepage.html', title=title)

@app.route("/prediction", methods=["GET", "POST"])
def prediction():
    title = "MGC | Prediction"
    
    if request.method == "GET":
        return render_template('prediction.html', title=title)
    
    # Handle POST request
    if 'audio_file' not in request.files:
        flash('No file selected')
        return render_template('prediction.html', title=title)
    
    audio_file = request.files['audio_file']
    
    if audio_file.filename == '':
        flash('No file selected')
        return render_template('prediction.html', title=title)
    
    if audio_file and allowed_file(audio_file.filename):
        try:
            # Save uploaded file temporarily
            filename = secure_filename(audio_file.filename)
            temp_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            audio_file.save(temp_path)
            
            # Handle MP3 conversion if needed
            if filename.lower().endswith('.mp3'):
                wav_filename = filename.rsplit('.', 1)[0] + '.wav'
                wav_path = os.path.join(app.config['UPLOAD_FOLDER'], wav_filename)
                
                if not convert_mp3_to_wav(temp_path, wav_path):
                    flash('Error converting MP3 file')
                    return render_template('prediction.html', title=title)
                
                processing_path = wav_path
            else:
                processing_path = temp_path
            
            # Process the audio file
            audio_features = process_input(processing_path, 30)
            
            # Clean up temporary files
            try:
                os.remove(temp_path)
                if filename.lower().endswith('.mp3'):
                    os.remove(wav_path)
            except:
                pass
            
            # Make prediction
            genre_dict = {
                0: "disco", 1: "pop", 2: "classical", 3: "metal", 
                4: "rock", 5: "blues", 6: "hiphop", 7: "reggae",
                8: "country", 9: "jazz"
            }
            
            X_to_predict = audio_features[np.newaxis, ..., np.newaxis]
            
            # Ensure the shape matches your model's expected input
            if X_to_predict.shape[2] != 13:  # NUM_MFCC
                # Reshape if necessary
                X_to_predict = X_to_predict.reshape(X_to_predict.shape[0], -1, 13, 1)
            
            prediction_proba = model.predict(X_to_predict)
            prediction = np.argmax(prediction_proba, axis=1)[0]
            
            # Get probabilities
            probabilities = prediction_proba[0]
            top_probability = max(probabilities) * 100
            
            # Get top 3 predictions
            top_3_indices = np.argsort(probabilities)[-3:][::-1]
            
            return render_template('prediction.html', 
                                title=title,
                                prediction=genre_dict[prediction],
                                probability=f"{top_probability:.2f}",
                                second_prediction=genre_dict[top_3_indices[1]],
                                second_probability=f"{probabilities[top_3_indices[1]] * 100:.2f}",
                                third_prediction=genre_dict[top_3_indices[2]],
                                third_probability=f"{probabilities[top_3_indices[2]] * 100:.2f}")
            
        except Exception as e:
            flash(f'Error processing file: {str(e)}')
            return render_template('prediction.html', title=title)
    
    else:
        flash('Invalid file type. Please upload WAV or MP3 files.')
        return render_template('prediction.html', title=title)

@app.route("/about")
def about():
    title = "MGC | About"
    return render_template('about.html', title=title)

@app.route("/project")
def project():
    title = "MGC | Project"
    return render_template('project.html', title=title)

@app.route('/contact', methods=['POST', 'GET'])
def contact():
    title = "MGC | Contact"
    
    if request.method == 'POST':
        full_name = request.form['full_name']
        email = request.form['email']
        phone_number = request.form['phone_number']
        url = request.form['url']
        message = request.form['message']
        time = datetime.now()

        try:
            # Email sending (configure with your actual email)
            server = smtplib.SMTP("smtp.gmail.com", 587)
            server.starttls()
            server.login("your_email@gmail.com", "your_app_password")
            server.sendmail("your_email@gmail.com", email, message)
            server.quit()
            
            # Database operations
            cursor = mysql.connection.cursor()
            cursor.execute('''INSERT INTO Contacts (full_name, email, phone_number, url, message, time) 
                           VALUES(%s,%s,%s,%s,%s,%s)''', 
                         (full_name, email, phone_number, url, message, time))
            mysql.connection.commit()
            cursor.close()
            
            flash('Message sent successfully!')
            
        except Exception as e:
            flash(f'Error sending message: {str(e)}')
    
    return render_template('contact.html', title=title)

if __name__ == "__main__":
    app.run(debug=True)