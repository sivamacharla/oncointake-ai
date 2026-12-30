/**
 * Set when the public demo is built (demo/Dockerfile). Every visitor sees the same records there, so
 * the controls that would change them are left out. The server refuses those requests as well.
 */
export const PUBLIC_DEMO = import.meta.env.VITE_PUBLIC_DEMO === "true";
