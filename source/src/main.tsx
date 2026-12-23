import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import TryIt from "./TryIt";
import "./styles.css";

createRoot(document.getElementById("root")!).render(<StrictMode><TryIt /></StrictMode>);
