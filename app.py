# Streamlit girişi: ortak PDF/FAISS + kullanıcı başına ayrı sohbet oturumu.
from pathlib import Path
import os

import streamlit as st
import streamlit.components.v1 as components

from engine import Session, DocumentStore, SharedKnowledgeBase
from frontend import component_directory

ROOT = Path(__file__).resolve().parent
# Üç dosya birlikte güncellenmelidir: yeni runtime fark protokolü eski JS ile karıştırılmamalı.
# Şema anahtarı, hot-reload sırasında eski Session/component nesnesinin tekrar kullanılmasını önler.
SESSION_SCHEMA_VERSION = "2026-09-17-desktop-responsive-v15"


@st.cache_resource
def component_definition(schema_version):
    return components.declare_component("research_studio", path=component_directory())


@st.cache_resource
def document_store(schema_version):
    return DocumentStore(os.getenv("RESEARCH_DATA_DIR", str(ROOT / "saved_documents")))


def api_key():
    try:
        key = str(st.secrets.get("OPENAI_API_KEY", ""))
    except (FileNotFoundError, st.errors.StreamlitSecretNotFoundError):
        key = ""
    return key or os.getenv("OPENAI_API_KEY", "")


@st.cache_resource
def shared_knowledge_base(schema_version):
    # Bu nesne process boyunca TEK'tir: bütün kullanıcılar aynı PDF/FAISS indeksine bağlanır.
    return SharedKnowledgeBase(
        api_key=api_key(),
        store=document_store(schema_version),
        default_pdf=os.getenv("DEFAULT_PDF_PATH", str(ROOT / "default.pdf")),
    )


# V1 custom component değeri setComponentValue() ile Python'a döner.
# Cloud dağıtımında komut yürütmesini yalnız on_change callback'ine bağlamak kırılgandı;
# component'in döndürdüğü command doğrudan fragment içinde dispatch edilir.
# command_id ayrıca burada filtrelenir; Session.seen_commands ikinci savunma katmanıdır.
def dispatch_component_command(session, command):
    if not isinstance(command, dict) or not isinstance(command.get("id"), str):
        return None
    ident = command["id"][:100]
    if st.session_state.get("_research_last_component_command") == ident:
        return None
    st.session_state["_research_last_component_command"] = ident
    session.dispatch(command)
    return command


def _dismiss_native_pdf_upload_dialog():
    # Dialog state must live outside the 100 ms polling fragment.  Clearing the
    # flag here prevents a later full-app rerun from reopening a dismissed modal.
    st.session_state["_research_native_pdf_open"] = False
    st.session_state["_research_native_pdf_generation"] = int(
        st.session_state.get("_research_native_pdf_generation", 0)
    ) + 1


@st.dialog("PDF yükle", width="small", on_dismiss=_dismiss_native_pdf_upload_dialog)
def native_pdf_upload_dialog():
    """PDF bytes are transferred by Streamlit's native upload endpoint.

    The custom component only opens this dialog; it never base64-encodes the PDF.
    After Streamlit has received the file, the existing SharedKnowledgeBase ingestion
    pipeline takes over unchanged.
    """
    session = st.session_state.research_session
    generation = int(st.session_state.get("_research_native_pdf_generation", 0))
    uploaded = st.file_uploader(
        "PDF dosyasını seçin veya buraya sürükleyin",
        type=["pdf"],
        accept_multiple_files=False,
        key=f"research-native-pdf-{generation}",
        help="En fazla 20 MB PDF yükleyebilirsiniz.",
    )
    if uploaded is None:
        st.caption("Dosya Streamlit'in yerel upload kanalından aktarılır; Base64 chunk gönderimi kullanılmaz.")
        return

    size = int(getattr(uploaded, "size", 0) or 0)
    if not 0 < size <= 20 * 1024 * 1024:
        st.error("Dosya en fazla 20 MB olabilir.")
        return

    st.caption(f"{uploaded.name} · {size / (1024 * 1024):.1f} MB")
    if st.button("Bu PDF'yi etkinleştir", type="primary", use_container_width=True):
        try:
            session.start_native_pdf_upload(uploaded.name, uploaded, size)
        except Exception as exc:
            st.error(str(exc))
            return
        st.session_state["_research_native_pdf_open"] = False
        st.session_state["_research_native_pdf_generation"] = generation + 1
        # A full rerun closes the top-level modal while the existing background
        # ingestion worker continues normally.
        st.rerun(scope="app")


# Fragment bütün uygulamayı değil bu bileşeni yoklar. Asıl hesaplama Session işçilerindedir.
# [D48] 250 ms (4 Hz) metni iri sıçramalarla gösteriyordu. 100 ms'de küçük
# fark paketleri alınır; değişiklik yoksa motor yalnız heartbeat üretir.
@st.fragment(run_every=0.1)
def studio():
    # OPTİMİZASYON: yalnız bu fragment yenilenir; PDF/model yükleme cache'tedir.
    # Hazır sunucu durumunun tarayıcıya ulaşması bu yoklama aralığını da bekleyebilir.
    session = st.session_state.research_session
    command = component_definition(SESSION_SCHEMA_VERSION)(
        snapshot=session.snapshot(incremental=True),
        key="research-studio",
        default=None,
    )
    handled = dispatch_component_command(session, command)
    if handled and handled.get("action") == "open_native_pdf_upload":
        # Do NOT render st.dialog from this 100 ms polling fragment.  The next
        # fragment tick would omit the deduplicated command and could tear down
        # the modal.  Persist intent in Session State, then open the dialog from
        # main() on a full-app rerun.
        st.session_state["_research_native_pdf_open"] = True
        st.rerun(scope="app")


def main():
    st.set_page_config(
        page_title="Akıllı Asistan",
        page_icon="📚",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(
        """
        <style>
        html,body,[data-testid="stAppViewContainer"],.stApp{margin:0;padding:0;background:#fafbfc}
        [data-testid="stHeader"],[data-testid="stToolbar"],#MainMenu,footer{display:none}
        .stMainBlockContainer,.block-container{max-width:none;padding:0!important}
        [data-testid="stVerticalBlock"]{gap:0}
        iframe[title*="research_studio"]{display:block;width:100%;border:0}
        /* DÜZELTME [D34]: Streamlit rerun sırasında eski elementin opacity'sini düşürür.
           Bu element bütün sohbet iframe'ini içerdiği için tüm ekran soluyordu.
           Yalnız bu bileşeni görünür tut; diğer Streamlit elementlerini etkileme.
           Gerçek bekleme, iframe içindeki Gönderiliyor/Aranıyor durumuyla gösterilir. */
        [data-testid="stElementContainer"]:has(iframe[title*="research_studio"]){opacity:1!important;transition:none!important}
        </style>
        """,
        unsafe_allow_html=True,
    )

    # Kod/hot-reload sonrasında eski Session sınıfı canlı kalmasın.
    if st.session_state.get("_research_session_version") != SESSION_SCHEMA_VERSION:
        old = st.session_state.pop("research_session", None)
        if old is not None:
            try:
                old.close()
            except Exception:
                pass
        st.session_state["_research_session_version"] = SESSION_SCHEMA_VERSION

    # Session kullanıcıya özeldir; knowledge base ise st.cache_resource ile globaldir.
    if "research_session" not in st.session_state:
        st.session_state.research_session = Session(shared_knowledge_base(SESSION_SCHEMA_VERSION))

    # The dialog is deliberately rendered at full-app level, independent of the
    # high-frequency custom-component polling fragment.  Widget interactions inside
    # the dialog then rerun only the dialog, as Streamlit intends.
    if st.session_state.get("_research_native_pdf_open", False):
        native_pdf_upload_dialog()

    studio()


if __name__ == "__main__":
    # `python app.py` ile çalıştırıldığında kendisini Streamlit CLI olarak açar.
    from streamlit.runtime.scriptrunner import get_script_run_ctx

    if get_script_run_ctx(suppress_warning=True) is None:
        import sys
        from streamlit.web import cli

        sys.argv = [
            "streamlit",
            "run",
            "--server.headless=false",
            "--server.address=0.0.0.0",
            "--browser.gatherUsageStats=false",
            "--runner.postScriptGC=false",
            str(Path(__file__).resolve()),
            *sys.argv[1:],
        ]
        raise SystemExit(cli.main())

    main()
