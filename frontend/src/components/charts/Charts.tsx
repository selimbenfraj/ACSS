import {
  Bar, BarChart, CartesianGrid, Cell, Line, LineChart, Pie, PieChart,
  ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";

const COLORS = ["#4776e6", "#18a999", "#f4a340", "#8a69d4"];
const axisProps = { tick: { fill: "#718096", fontSize: 11 }, axisLine: false, tickLine: false };

export function PredictionsChart({ data }: { data: { time: string; count: number }[] }) {
  return <div className="chart-wrap"><ResponsiveContainer width="100%" height="100%"><LineChart data={data} margin={{ top: 8, right: 10, left: -18, bottom: 0 }}><CartesianGrid stroke="#edf0f5" vertical={false} /><XAxis dataKey="time" {...axisProps} /><YAxis allowDecimals={false} {...axisProps} /><Tooltip /><Line type="monotone" dataKey="count" name="Predictions" stroke="#4776e6" strokeWidth={2.5} dot={false} activeDot={{ r: 5 }} /></LineChart></ResponsiveContainer></div>;
}

export function DistributionChart({ data }: { data: { label: string; count: number }[] }) {
  return <div className="chart-wrap"><ResponsiveContainer width="100%" height="100%"><PieChart><Pie data={data} dataKey="count" nameKey="label" innerRadius={55} outerRadius={88} paddingAngle={3}>{data.map((entry, index) => <Cell key={entry.label} fill={COLORS[index % COLORS.length]} />)}</Pie><Tooltip /></PieChart></ResponsiveContainer><div className="chart-legend">{data.map((entry, index) => <span key={entry.label}><i style={{ backgroundColor: COLORS[index % COLORS.length] }} />{entry.label}<b>{entry.count}</b></span>)}</div></div>;
}

export function BarMetricsChart({ data, dataKey, label }: { data: { name: string; value: number }[]; dataKey: string; label: string }) {
  return <div className="chart-wrap"><ResponsiveContainer width="100%" height="100%"><BarChart data={data} margin={{ top: 8, right: 8, left: -18, bottom: 30 }}><CartesianGrid stroke="#edf0f5" vertical={false} /><XAxis dataKey="name" angle={-18} textAnchor="end" interval={0} height={48} {...axisProps} /><YAxis {...axisProps} /><Tooltip /><Bar dataKey={dataKey} name={label} fill="#4776e6" radius={[5, 5, 0, 0]} /></BarChart></ResponsiveContainer></div>;
}
