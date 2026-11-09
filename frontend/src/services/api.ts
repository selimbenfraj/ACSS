export type ApiTicket = {
  id: number; reference: string; title: string; description: string;
  requester_name: string; requester_email: string; lane: 'Internal'|'External';
  category: string; priority: 'Critical'|'High'|'Medium'|'Low'; status: 'Open'|'In progress'|'Pending'|'Resolved';
  sentiment: 'Negative'|'Neutral'|'Positive'; team: string; assignee: string;
  ai_draft: string; ai_confidence: number; classification_source: string; ai_model_version: string; feedback: string; created_at: string; updated_at: string;
}
const API = '/api/v1'
export async function apiRequest<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API}${path}`, {
    ...init,
    headers: { 'Content-Type': 'application/json', ...(init?.headers || {}) },
  })
  if (!response.ok) throw new Error(`API request failed (${response.status})`)
  return response.json() as Promise<T>
}
