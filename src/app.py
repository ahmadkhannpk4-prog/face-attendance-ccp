"""
app.py — Streamlit Web Interface for the Face Attendance System.
Run with: streamlit run src/app.py
"""
import streamlit as st
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import pandas as pd
from pathlib import Path
import src.system as sys_backend

# Page config
st.set_page_config(page_title="Face Attendance System", layout="wide")
st.title("🎓 Automated Attendance via Face Recognition")

# Ensure temp directory exists for uploaded files
TMP_DIR = Path("data/tmp")
TMP_DIR.mkdir(parents=True, exist_ok=True)

# Sidebar
st.sidebar.header("Navigation")
page = st.sidebar.radio("Go to", ["Enroll Student", "Mark Attendance", "Admin Panel"])

# ==========================================
# PAGE 1: ENROLLMENT
# ==========================================
if page == "Enroll Student":
    st.header("Enroll a New Student")
    st.write("Upload 3 to 10 photos of the student from different angles.")
    
    col1, col2 = st.columns(2)
    with col1:
        student_id = st.text_input("Student ID (e.g., ahmad-005)")
        course = st.text_input("Course Code (e.g., CS-301)")
    with col2:
        uploaded_files = st.file_uploader("Upload Face Images", accept_multiple_files=True, type=["jpg", "png", "jpeg"])
        
    if st.button("Enroll Student"):
        if not student_id or not course or not uploaded_files:
            st.error("Please fill all fields and upload images.")
        else:
            # Save uploaded files temporarily
            image_paths = []
            for i, file in enumerate(uploaded_files):
                p = TMP_DIR / f"enroll_{student_id}_{i}.jpg"
                with open(p, "wb") as f:
                    f.write(file.getbuffer())
                image_paths.append(str(p))
            
            # Create an argparse-like mock object for system.py
            class Args: pass
            args = Args()
            args.student_id = student_id
            args.course = course
            args.images = image_paths
            
            try:
                sys_backend.cmd_enroll(args)
                st.success(f"Successfully enrolled {student_id} in {course}!")
            except Exception as e:
                st.error(f"Error during enrollment: {e}")

# ==========================================
# PAGE 2: MARK ATTENDANCE
# ==========================================
elif page == "Mark Attendance":
    st.header("Mark Attendance")
    st.write("Upload a classroom photo or a single face image.")
    
    course = st.text_input("Course Code", value="course_demo")
    uploaded_file = st.file_uploader("Upload Frame", type=["jpg", "png", "jpeg"])
    
    if st.button("Process Frame"):
        if not uploaded_file:
            st.error("Please upload an image.")
        else:
            p = TMP_DIR / "mark_frame.jpg"
            with open(p, "wb") as f:
                f.write(uploaded_file.getbuffer())
                
            class Args: pass
            args = Args()
            args.frame = str(p)
            args.course = course
            
            # Capture stdout to show in UI
            import io, contextlib
            f = io.StringIO()
            try:
                with contextlib.redirect_stdout(f):
                    sys_backend.cmd_mark(args)
                output = f.getvalue()
                st.text_area("System Output", output, height=200)
                
                # Display the image alongside
                st.image(str(p), caption="Processed Frame", width=300)
                
                if "MARKED PRESENT" in output:
                    st.success("Attendance Marked Successfully!")
                elif "flagged for REVIEW" in output:
                    st.warning("Face flagged for manual review.")
                elif "REJECTED" in output:
                    st.error("Access Denied (Liveness failed or Unknown person).")
            except Exception as e:
                st.error(f"Error processing frame: {e}")

# ==========================================
# PAGE 3: ADMIN PANEL
# ==========================================
elif page == "Admin Panel":
    st.header("Admin Panel")
    
    import sqlite3
    DB_PATH = Path("data/attendance.db")
    
    if not DB_PATH.exists():
        st.warning("Database does not exist yet. Enroll a student first.")
    else:
        con = sqlite3.connect(DB_PATH)
        
        tab1, tab2, tab3 = st.tabs(["Attendance Records", "Pending Reviews", "Delete Student Data"])
        
        with tab1:
            st.subheader("Attendance Records")
            df = pd.read_sql_query("SELECT * FROM attendance ORDER BY timestamp DESC", con)
            st.dataframe(df, use_container_width=True)
            
            # Export CSV button
            csv = df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="Download CSV",
                data=csv,
                file_name="attendance_export.csv",
                mime="text/csv",
            )
            
        with tab2:
            st.subheader("Pending Reviews")
            df_review = pd.read_sql_query("SELECT * FROM attendance WHERE decision='review' AND reviewed=0", con)
            if df_review.empty:
                st.info("No pending reviews.")
            else:
                st.dataframe(df_review, use_container_width=True)
                st.write("Reviewing requires backend CLI for now (`python -m src.system admin-override <id> accept`)")
                
        with tab3:
            st.subheader("Delete Student Data (Privacy by Design)")
            st.write("This deletes the student's face template and all their attendance records.")
            del_id = st.text_input("Student ID to delete:")
            if st.button("Delete Data"):
                class Args: pass
                args = Args()
                args.student_id = del_id
                try:
                    sys_backend.cmd_delete(args)
                    st.success(f"Deleted all data for {del_id}")
                except Exception as e:
                    st.error(f"Error: {e}")
