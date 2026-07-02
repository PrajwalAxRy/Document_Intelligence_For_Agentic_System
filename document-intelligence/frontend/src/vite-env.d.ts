/// <reference types="vite/client" />

interface ImportMetaEnv {
  readonly VITE_API_BASE?: string;
  readonly VITE_DOC_ID?: string;
  readonly VITE_DOC_VERSION?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
