import { fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { DemoApp } from "../src/demo/DemoApp";

function jsonResponse(body:unknown,status=200) { return {ok:status>=200&&status<300,status,json:async()=>body}; }
const roleButton: Record<string,string> = { Customer:"Customer", Employee:"Internal team", "Support Agent":"Support agent" };
function continueAs(role="Support Agent", name="Alex Morgan") {
  fireEvent.click(screen.getByLabelText(roleButton[role]));
  fireEvent.change(screen.getByRole("textbox", { name:"Your display name" }), { target:{ value:name } });
  fireEvent.click(screen.getByRole("button", { name:/Continue to workspace/ }));
}
function enterDemo(role="Support Agent", name="Alex Morgan") { render(<DemoApp />); continueAs(role,name); }

describe("isolated ACSS demonstration", () => {
  beforeEach(() => { localStorage.clear(); sessionStorage.clear(); });

  it("opens on the project home and offers customer, internal, and agent demo sign-in", () => {
    render(<DemoApp />);
    expect(screen.getByRole("heading", { name:"Support that keeps people moving." })).toBeInTheDocument();
    expect(screen.getByRole("button", { name:/Customer/ })).toBeInTheDocument();
    expect(screen.getByRole("button", { name:/Internal team/ })).toBeInTheDocument();
    expect(screen.getByRole("button", { name:/Support agent/ })).toBeInTheDocument();
    expect(screen.getByText(/does not verify an identity or secure real tickets/i)).toBeInTheDocument();
  });

  it("shows Experiments and Model Registry to the internal workspace", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse({ state:"available", tracking_uri:"http://127.0.0.1:5001", ui_url:"http://127.0.0.1:5001", experiments:[], registry_available:true, registered_models:[], read_only:true })));
    enterDemo("Employee");
    expect(screen.getByRole("button", { name:"Experiments" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name:"Model Registry" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name:"Model Registry" }));
    expect(await screen.findByRole("heading", { name:"No model versions registered" })).toBeInTheDocument();
  });

  it("renders registered model versions and aliases returned by MLflow", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse({ state:"available", tracking_uri:"http://127.0.0.1:5001", ui_url:"http://127.0.0.1:5001", experiments:[], registry_available:true, registered_models:[{ name:"acss-verified-fixture", latest_versions:[{version:"3",status:"READY"},{version:"2",status:"READY"}], aliases:{candidate:"3"} }], read_only:true })));
    enterDemo("Employee");
    fireEvent.click(screen.getByRole("button", { name:"Model Registry" }));
    expect(await screen.findByRole("heading", { name:"acss-verified-fixture" })).toBeInTheDocument();
    expect(screen.getByText("Version 3")).toBeInTheDocument();
    expect(screen.getByText("candidate")).toBeInTheDocument();
    expect(screen.getByText("v3")).toBeInTheDocument();
    expect(screen.getByText(/does not create versions, assign aliases, or promote a champion/i)).toBeInTheDocument();
  });

  it("shows the synthetic environment and scripted evidence in the agent workspace", () => {
    enterDemo();
    expect(screen.getByText("SANDBOX WORKSPACE")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Agent Workspace" }));
    fireEvent.click(screen.getByRole("button", { name: /Draft with Copilot/i }));
    expect(screen.getByText("Corporate VPN Troubleshooting Guide")).toBeInTheDocument();
    expect(screen.getByText(/Provider: acss-scripted-demo-rag-v1/)).toBeInTheDocument();
    expect(screen.getByText(/not a live model response/i)).toBeInTheDocument();
  });

  it("simulates and confirms an incident without contacting a service", () => {
    enterDemo();
    fireEvent.click(screen.getByRole("button", { name:"Overview" }));
    fireEvent.click(screen.getByRole("button", { name: /simulate vpn outage/i }));
    expect(screen.getByText("Anomaly signal detected")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Confirm incident" }));
    expect(screen.getByText("Incident confirmed")).toBeInTheDocument();
  });

  it("creates a ticket in the browser-local demo state", () => {
    enterDemo("Employee");
    fireEvent.change(screen.getByPlaceholderText("e.g. VPN connection issue"), { target: { value: "Demo software request" } });
    fireEvent.change(screen.getByPlaceholderText(/describe what happened/i), { target: { value: "Please help install a demo application." } });
    fireEvent.click(screen.getByRole("button", { name: "Submit request" }));
    expect(screen.getAllByText("Demo software request").length).toBeGreaterThan(0);
    expect(screen.getByRole("heading", { name:"Demo software request" })).toBeInTheDocument();
    expect(screen.getByText(/A support agent has not replied yet/)).toBeInTheDocument();
    expect(localStorage.getItem("acss_demo_release_v1")).toContain("Demo software request");
  });

  it("matches a supported VPN request to its scripted fixture without inventing a general result", () => {
    enterDemo("Employee");
    fireEvent.change(screen.getByPlaceholderText("e.g. VPN connection issue"), { target: { value: "Corporate VPN connection failure" } });
    fireEvent.change(screen.getByPlaceholderText(/describe what happened/i), { target: { value: "Error 809 appears when I connect." } });
    fireEvent.click(screen.getByRole("button", { name: "Submit request" }));
    expect(screen.getByRole("heading", { name:"Corporate VPN connection failure" })).toBeInTheDocument();
    expect(localStorage.getItem("acss_demo_release_v1")).toContain('"scenarioId":"vpn-connection"');
    fireEvent.click(screen.getByRole("button", { name:"Sign out" }));
    continueAs("Support Agent");
    fireEvent.click(screen.getByRole("button", { name:/Draft with Copilot/i }));
    expect(screen.getByText("Corporate VPN Troubleshooting Guide")).toBeInTheDocument();
  });

  it("keeps the customer role inside customer navigation and knowledge scope", () => {
    enterDemo("Customer");
    expect(screen.getByText("How can we help?")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Agent Workspace" })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Knowledge Base" }));
    expect(screen.getAllByText("Duplicate Payment Investigation Procedure").length).toBeGreaterThan(0);
    expect(screen.queryByText("Corporate VPN Troubleshooting Guide")).not.toBeInTheDocument();
  });

  it("keeps the payment incident scenario within the external customer lane", () => {
    enterDemo();
    fireEvent.click(screen.getByRole("button", { name:"Overview" }));
    fireEvent.click(screen.getByRole("button", { name: "Simulate VPN outage" }));
    fireEvent.click(screen.getByRole("button", { name: "Payment scenario" }));
    expect(screen.getByText("Payment gateway service degradation")).toBeInTheDocument();
    expect(screen.getByText("External customer billing lane only")).toBeInTheDocument();
    expect(screen.queryByText("Corporate VPN service degradation")).not.toBeInTheDocument();
    expect(screen.getByText("Duplicate subscription payment")).toBeInTheDocument();
  });

  it("filters synthetic executive volume for 7, 14, and 30 day windows", () => {
    enterDemo();
    fireEvent.click(screen.getByRole("button", { name:"Overview" }));
    const range = screen.getByRole("combobox", { name: "Overview date range" });
    expect(screen.getByText("Tickets · 30 days")).toBeInTheDocument();
    expect(screen.getByText("12,846")).toBeInTheDocument();

    fireEvent.change(range, { target: { value: "7" } });
    expect(screen.getByText("Tickets · 7 days")).toBeInTheDocument();
    expect(screen.queryByText("12,846")).not.toBeInTheDocument();

    fireEvent.change(range, { target: { value: "14" } });
    expect(screen.getByText("Tickets · 14 days")).toBeInTheDocument();

    fireEvent.change(range, { target: { value: "30" } });
    expect(screen.getByText("Tickets · 30 days")).toBeInTheDocument();
    expect(screen.getByText("12,846")).toBeInTheDocument();
  });

  it("ends the demo session without deleting locally saved requests", () => {
    enterDemo("Customer", "Maya Demo");
    fireEvent.change(screen.getByPlaceholderText("e.g. VPN connection issue"), { target:{ value:"Demo saved request" } });
    fireEvent.change(screen.getByPlaceholderText(/Describe what happened/i), { target:{ value:"Synthetic description" } });
    fireEvent.click(screen.getByRole("button", { name:"Submit request" }));
    fireEvent.click(screen.getByRole("button", { name:"Sign out" }));
    expect(screen.getByRole("heading", { name:"Support that keeps people moving." })).toBeInTheDocument();
    expect(localStorage.getItem("acss_demo_release_v1")).toContain("Demo saved request");
    expect(sessionStorage.getItem("acss_demo_session_v1")).toBeNull();
  });

  it("shows an agent reply to the requester after returning to the requester session", () => {
    enterDemo("Customer", "Maya Demo");
    fireEvent.change(screen.getByPlaceholderText("e.g. VPN connection issue"), { target:{ value:"Demo ticket with agent reply" } });
    fireEvent.change(screen.getByPlaceholderText(/Describe what happened/i), { target:{ value:"Synthetic ticket text" } });
    fireEvent.click(screen.getByRole("button", { name:"Submit request" }));
    fireEvent.click(screen.getByRole("button", { name:"Sign out" }));
    continueAs("Support Agent", "Sam Agent");
    fireEvent.change(screen.getByLabelText("Reply draft"), { target:{ value:"We reviewed your request and will follow up shortly." } });
    fireEvent.click(screen.getByRole("button", { name:/Send reviewed reply/i }));
    fireEvent.click(screen.getByRole("button", { name:"Sign out" }));
    continueAs("Customer", "Maya Demo");
    expect(screen.getByText("We reviewed your request and will follow up shortly.")).toBeInTheDocument();
    expect(screen.getAllByText("In progress").length).toBeGreaterThan(0);
  });
});
