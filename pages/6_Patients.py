from utils.language import tr
import sqlcipher3 as sqlite3
from datetime import date

import streamlit as st

from utils.patient_manager import (
    build_patient_export,
    delete_patient,
    get_patient_history,
    register_patient,
    search_patients,
)
from utils.ui import user
from utils.workflow import audit


def _mark_patient_export_downloaded(patient_id: str, fingerprint: str) -> None:
    audit(user(), "Patient export", patient_id)
    downloaded = st.session_state.get("downloaded_patient_exports", {})
    st.session_state["downloaded_patient_exports"] = {
        **downloaded,
        patient_id: fingerprint,
    }


st.title(tr("Patients"))
tab_register, tab_search = st.tabs([tr("Register patient"), tr("Search patients")])

with tab_register:
    if "registered_id" in st.session_state:
        st.success("Patient registered: " + st.session_state.pop("registered_id"))
    sequence = st.session_state.get("registration_sequence", 0)
    with st.form(f"patient_registration_{sequence}"):
        st.subheader("Required patient details")
        full_name = st.text_input(tr("Full name"))
        dob = st.date_input(
            tr("Date of birth"),
            value=None,
            min_value=date(1900, 1, 1),
            max_value=date.today(),
        )
        age = st.number_input(
            "Age (if date of birth is unavailable)",
            min_value=0,
            max_value=130,
            value=None,
        )

        col1, col2 = st.columns(2)
        with col1:
            gender = st.selectbox(
                tr("Gender"),
                ["", "Female", "Male", "Intersex", "Prefer not to say", "Other"],
            )
            contact_number = st.text_input(tr("Contact number"))
            diabetes_type = st.selectbox(
                tr("Diabetes type"), ["", "Type 1", "Type 2", "Gestational", "Unknown"]
            )
        with col2:
            email = st.text_input(tr("Email"))
            address = st.text_area(tr("Address"), height=80)
            diabetes_duration = st.text_input(tr("Diabetes duration"))

        medical_history = st.text_area(tr("Relevant medical history"))
        eye_history = st.text_area("Relevant eye history")

        st.subheader(tr("Informed consent"))
        consent_image = st.checkbox(
            "I consent to image processing for diabetic retinopathy screening."
        )
        consent_storage = st.checkbox(
            "I consent to secure storage of this patient record and screening data."
        )
        allow_duplicate = st.checkbox(
            "Create this record anyway after checking the duplicate warning."
        )

        submitted = st.form_submit_button(tr("Register patient"), type="primary")

    if submitted:
        try:
            patient = register_patient(
                full_name,
                date_of_birth=dob if dob else None,
                age_years=age if not dob else None,
                gender=gender,
                contact_number=contact_number,
                email=email,
                address=address,
                diabetes_type=diabetes_type,
                diabetes_duration=diabetes_duration,
                medical_history=medical_history,
                eye_history=eye_history,
                consent_image_processing=consent_image,
                consent_data_storage=consent_storage,
                allow_duplicate=allow_duplicate,
            )
            audit(user(), "Registered patient", patient["patient_id"])
            st.session_state.update(
                registered_id=patient["patient_id"], registration_sequence=sequence + 1
            )
            st.rerun()
        except (ValueError, KeyError) as error:
            st.error(str(error))

with tab_search:
    query = st.text_input("Search by patient ID, name, phone, or email")
    patients = search_patients(query)
    if len(patients) > 50:
        st.caption("Showing first 50. Refine search for more.")
    if not patients:
        st.info("No patient records found.")
    for patient in patients[:50]:
        with st.expander(
            f"{patient['patient_id']} · {patient['full_name']} "
            f"· {patient.get('date_of_birth') or 'Age ' + str(patient['age_years'] if patient.get('age_years') is not None else '-')}"
        ):
            col1, col2, col3 = st.columns(3)
            with col1:
                st.write("**Gender:**", patient.get("gender") or "Not recorded")
                st.write(
                    "**Contact:**", patient.get("contact_number") or "Not recorded"
                )
                st.write("**Email:**", patient.get("email") or "Not recorded")
            with col2:
                st.write(
                    "**Diabetes:**", patient.get("diabetes_type") or "Not recorded"
                )
                st.write(
                    "**Duration:**", patient.get("diabetes_duration") or "Not recorded"
                )
                st.write(
                    "**Consent:**",
                    "Recorded"
                    if patient["consent_image_processing"]
                    and patient["consent_data_storage"]
                    else "Incomplete",
                )
            with col3:
                st.write("**Address:**", patient.get("address") or "Not recorded")
                st.write(
                    "**Medical history:**",
                    patient.get("medical_history") or "Not recorded",
                )
                st.write(
                    "**Eye history:**", patient.get("eye_history") or "Not recorded"
                )

            try:
                history = get_patient_history(patient["patient_id"])
            except KeyError:
                history = {
                    "screenings": [],
                    "referrals": [],
                    "followups": [],
                    "clinician_reviews": [],
                }
            st.caption(
                f"Screenings: {len(history['screenings'])} · "
                f"Referrals: {len(history['referrals'])} · "
                f"Follow-ups: {len(history['followups'])} · "
                f"Clinician reviews: {len(history['clinician_reviews'])}"
            )

            if st.session_state.role != "Admin":
                continue
            from utils.patient_manager import update_patient

            with st.form("consent" + patient["patient_id"]):
                ci = st.checkbox(
                    "Image processing allowed",
                    bool(patient["consent_image_processing"]),
                )
                cs = st.checkbox(
                    "Storage allowed", bool(patient["consent_data_storage"])
                )
                if st.form_submit_button("Update consent"):
                    update_patient(
                        patient["patient_id"],
                        dict(consent_image_processing=ci, consent_data_storage=cs),
                    )
                    audit(user(), "Consent updated", patient["patient_id"])
                    st.rerun()
            if not st.checkbox(
                "Prepare personal data export", key="prep" + patient["patient_id"]
            ):
                continue
            try:
                export_data, missing_reports, export_fingerprint = build_patient_export(
                    patient["patient_id"]
                )
            except (
                KeyError,
                OSError,
                ValueError,
                RuntimeError,
                sqlite3.Error,
            ) as error:
                st.error(f"Could not prepare the patient export: {error}")
                continue

            st.download_button(
                "Download patient record and history (.zip)",
                data=export_data,
                file_name=f"{patient['patient_id']}_patient_history.zip",
                mime="application/zip",
                key=f"download_patient_export_{patient['patient_id']}",
                on_click=_mark_patient_export_downloaded,
                args=(patient["patient_id"], export_fingerprint),
            )
            if missing_reports:
                st.warning(
                    "Some saved screening PDFs were unavailable and were not "
                    "included: " + ", ".join(missing_reports)
                )

            previous_exports = st.session_state.get("downloaded_patient_exports", {})
            downloaded = (
                previous_exports.get(patient["patient_id"]) == export_fingerprint
            )
            if patient["patient_id"] in previous_exports and not downloaded:
                st.warning(
                    "Patient data changed. Download the latest export before deletion."
                )
            confirmed = st.checkbox(
                "I have downloaded this export and understand deletion is permanent.",
                key=f"confirm_patient_delete_{patient['patient_id']}",
                disabled=not downloaded,
            )
            if st.button(
                "Delete patient and all associated history",
                key=f"delete_patient_{patient['patient_id']}",
                type="secondary",
                disabled=not downloaded or not confirmed,
            ):
                try:
                    delete_patient(patient["patient_id"])
                    audit(user(), "Deleted patient", patient["patient_id"])
                except RuntimeError as error:
                    st.error(f"Deletion completed with a cleanup issue: {error}")
                except (KeyError, OSError, ValueError, sqlite3.Error) as error:
                    st.error(f"Patient deletion did not complete: {error}")
                else:
                    previous_exports.pop(patient["patient_id"], None)
                    st.session_state["downloaded_patient_exports"] = previous_exports
                    st.success("Patient and associated history deleted.")
                    st.rerun()
