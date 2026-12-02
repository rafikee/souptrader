import dash
from dash import html, dcc, dash_table, callback, Input, Output
import pandas as pd
import sqlite3
import os
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DB_PATH = os.path.join(PROJECT_ROOT, 'data', 'souptrader.db')

HYPOTHETICAL_INVESTMENT = 10_000

dash.register_page(__name__, path="/screener-performance", name="Screener Performance")


def _conn():
    # Read-only: the dashboard never writes, and its data mount is read-only too.
    return sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)


VERSION = 'v2'

BUYING = "Buys at next open"
SELLING = "Sells at next open"


def _get_open_positions(version):
    """Everything not yet sold: waiting to buy, held, or waiting to sell."""
    try:
        conn = _conn()
        signals = pd.read_sql_query(
            "SELECT ticker, signal_date, entry_date, entry_price, exit_signal_date "
            "FROM screener_signals "
            "WHERE screener_version = ? AND exit_date IS NULL "
            "ORDER BY signal_date, ticker",
            conn, params=[version],
        )
        latest = pd.read_sql_query(
            "SELECT t.ticker, t.close_price AS current_price, t.score "
            "FROM screener_tracker t "
            "INNER JOIN ("
            "  SELECT ticker, MAX(date) AS max_date "
            "  FROM screener_tracker WHERE screener_version = ? GROUP BY ticker"
            ") m ON t.ticker = m.ticker AND t.date = m.max_date "
            "WHERE t.screener_version = ?",
            conn, params=[version, version],
        )
        conn.close()
    except (sqlite3.Error, pd.errors.DatabaseError):
        # No database yet, or the tracker tables have not been created.
        return pd.DataFrame()
    if signals.empty:
        return pd.DataFrame()

    df = signals.merge(latest, on='ticker', how='left')
    df['status'] = "Open"
    df.loc[df['exit_signal_date'].notna(), 'status'] = SELLING
    df.loc[df['entry_date'].isna(), 'status'] = BUYING

    today = datetime.now()
    df['days_held'] = df['entry_date'].apply(
        lambda d: (today - datetime.strptime(d, '%Y-%m-%d')).days if pd.notna(d) else None
    )
    # Not bought yet means no entry price, so these stay empty for those rows.
    df['shares'] = HYPOTHETICAL_INVESTMENT / df['entry_price']
    df['current_value'] = df['shares'] * df['current_price']
    df['pnl'] = df['current_value'] - HYPOTHETICAL_INVESTMENT
    df['pnl_pct'] = (df['current_price'] - df['entry_price']) / df['entry_price'] * 100
    return df


def _get_closed_positions(version):
    try:
        conn = _conn()
        df = pd.read_sql_query(
            "SELECT ticker, entry_date, exit_date, entry_price, exit_price, return_pct "
            "FROM screener_signals "
            "WHERE screener_version = ? AND exit_date IS NOT NULL "
            "ORDER BY exit_date DESC",
            conn, params=[version],
        )
        conn.close()
    except (sqlite3.Error, pd.errors.DatabaseError):
        return pd.DataFrame()

    if df.empty:
        return pd.DataFrame()

    df['days_held'] = df.apply(
        lambda r: (datetime.strptime(r['exit_date'], '%Y-%m-%d')
                   - datetime.strptime(r['entry_date'], '%Y-%m-%d')).days,
        axis=1,
    )
    df['shares'] = HYPOTHETICAL_INVESTMENT / df['entry_price']
    df['pnl'] = df['shares'] * (df['exit_price'] - df['entry_price'])
    return df


# ── Styling constants ──

CARD_STYLE = {
    'display': 'inline-block', 'width': '180px', 'padding': '18px 14px',
    'margin': '8px', 'borderRadius': '8px', 'textAlign': 'center',
    'backgroundColor': '#fff', 'boxShadow': '0 1px 4px rgba(0,0,0,.1)',
}
CARD_LABEL = {'fontSize': '12px', 'color': '#7f8c8d', 'marginBottom': '4px'}
CARD_VALUE = {'fontSize': '22px', 'fontWeight': 'bold', 'color': '#2c3e50'}

TABLE_STYLE = {
    'overflowX': 'auto', 'margin': '0 auto',
    'border': '1px solid #ddd',
}
CELL_STYLE = {
    'textAlign': 'center', 'padding': '8px', 'fontSize': '13px',
    'border': '1px solid #eee', 'whiteSpace': 'normal',
}
HEADER_STYLE = {
    'backgroundColor': '#f2f2f2', 'fontWeight': 'bold',
    'border': '1px solid #ddd', 'fontSize': '13px',
}


def _summary_cards(open_df, closed_df):
    # Only positions that have actually been bought count as money deployed.
    held = open_df[open_df['entry_price'].notna()] if len(open_df) else open_df
    n_open = len(held)
    total_deployed = n_open * HYPOTHETICAL_INVESTMENT
    current_value = held['current_value'].sum() if n_open else 0
    unrealized_pnl = held['pnl'].sum() if n_open else 0
    unrealized_pct = (unrealized_pnl / total_deployed * 100) if total_deployed else 0

    n_closed = len(closed_df)
    wins = len(closed_df[closed_df['return_pct'] > 0]) if n_closed else 0
    win_rate = (wins / n_closed * 100) if n_closed else 0
    realized_pnl = closed_df['pnl'].sum() if n_closed else 0
    avg_return = closed_df['return_pct'].mean() if n_closed else 0

    def card(label, value, color=None):
        style = {**CARD_VALUE}
        if color:
            style['color'] = color
        return html.Div([
            html.Div(label, style=CARD_LABEL),
            html.Div(value, style=style),
        ], style=CARD_STYLE)

    pnl_color = '#27ae60' if unrealized_pnl >= 0 else '#e74c3c'
    realized_color = '#27ae60' if realized_pnl >= 0 else '#e74c3c'

    return html.Div([
        card("Open Positions", str(n_open)),
        card("Capital Deployed", f"${total_deployed:,.0f}"),
        card("Current Value", f"${current_value:,.0f}"),
        card("Unrealized P&L", f"${unrealized_pnl:,.0f} ({unrealized_pct:+.1f}%)", pnl_color),
        card("Closed Trades", str(n_closed)),
        card("Win Rate", f"{win_rate:.0f}%" if n_closed else "—"),
        card("Realized P&L", f"${realized_pnl:,.0f}" if n_closed else "—", realized_color if n_closed else None),
        card("Avg Return", f"{avg_return:+.1f}%" if n_closed else "—"),
    ], style={'textAlign': 'center', 'marginBottom': '30px'})


def _format_open_table(df):
    if df.empty:
        return html.P("No open positions.", style={'textAlign': 'center', 'color': '#95a5a6'})

    def fmt(pattern):
        return lambda x: pattern.format(x) if pd.notna(x) else "—"

    display = pd.DataFrame({
        'Ticker': df['ticker'],
        'Status': df['status'],
        'Listed': df['signal_date'],
        'Bought': df['entry_date'].fillna("—"),
        'Days Held': df['days_held'].apply(fmt("{:.0f}")),
        'Entry Price': df['entry_price'].apply(fmt("${:,.2f}")),
        'Current Price': df['current_price'].apply(fmt("${:,.2f}")),
        'Shares ($10K)': df['shares'].apply(fmt("{:,.1f}")),
        'Current Value': df['current_value'].apply(fmt("${:,.0f}")),
        'P&L ($)': df['pnl'].apply(fmt("${:+,.0f}")),
        'P&L (%)': df['pnl_pct'].apply(fmt("{:+.1f}%")),
        '_pnl_raw': df['pnl'].fillna(0),
    })
    if 'score' in df.columns and df['score'].notna().any():
        display.insert(1, 'Score', df['score'].apply(lambda x: f"{x:.0f}" if pd.notna(x) else "—"))

    columns = [{"name": c, "id": c} for c in display.columns if not c.startswith('_')]

    return dash_table.DataTable(
        columns=columns,
        data=display.to_dict("records"),
        style_table=TABLE_STYLE,
        style_cell=CELL_STYLE,
        style_header=HEADER_STYLE,
        style_data_conditional=[
            {'if': {'filter_query': '{_pnl_raw} > 0', 'column_id': 'P&L ($)'}, 'color': '#27ae60', 'fontWeight': 'bold'},
            {'if': {'filter_query': '{_pnl_raw} < 0', 'column_id': 'P&L ($)'}, 'color': '#e74c3c', 'fontWeight': 'bold'},
            {'if': {'filter_query': '{_pnl_raw} > 0', 'column_id': 'P&L (%)'}, 'color': '#27ae60', 'fontWeight': 'bold'},
            {'if': {'filter_query': '{_pnl_raw} < 0', 'column_id': 'P&L (%)'}, 'color': '#e74c3c', 'fontWeight': 'bold'},
        ],
        sort_action='native',
        page_size=50,
    )


def _format_closed_table(df):
    if df.empty:
        return html.P("No closed trades yet.", style={'textAlign': 'center', 'color': '#95a5a6'})

    display = pd.DataFrame({
        'Ticker': df['ticker'],
        'Entry Date': df['entry_date'],
        'Exit Date': df['exit_date'],
        'Days Held': df['days_held'],
        'Entry Price': df['entry_price'].apply(lambda x: f"${x:,.2f}"),
        'Exit Price': df['exit_price'].apply(lambda x: f"${x:,.2f}"),
        'Return (%)': df['return_pct'].apply(lambda x: f"{x:+.1f}%"),
        'P&L ($)': df['pnl'].apply(lambda x: f"${x:+,.0f}"),
        '_return_raw': df['return_pct'],
    })

    columns = [{"name": c, "id": c} for c in display.columns if not c.startswith('_')]

    return dash_table.DataTable(
        columns=columns,
        data=display.to_dict("records"),
        style_table=TABLE_STYLE,
        style_cell=CELL_STYLE,
        style_header=HEADER_STYLE,
        style_data_conditional=[
            {'if': {'filter_query': '{_return_raw} > 0', 'column_id': 'Return (%)'}, 'color': '#27ae60', 'fontWeight': 'bold'},
            {'if': {'filter_query': '{_return_raw} < 0', 'column_id': 'Return (%)'}, 'color': '#e74c3c', 'fontWeight': 'bold'},
            {'if': {'filter_query': '{_return_raw} > 0', 'column_id': 'P&L ($)'}, 'color': '#27ae60', 'fontWeight': 'bold'},
            {'if': {'filter_query': '{_return_raw} < 0', 'column_id': 'P&L ($)'}, 'color': '#e74c3c', 'fontWeight': 'bold'},
        ],
        sort_action='native',
        page_size=50,
    )


def create_layout():
    return html.Div([
        html.H2("Screener Performance",
                 style={'textAlign': 'center', 'marginBottom': '10px', 'color': '#2c3e50'}),
        html.P("A hypothetical $10K in every stock the CANSLIM screener lists.",
               style={'textAlign': 'center', 'color': '#7f8c8d', 'marginBottom': '6px'}),
        html.P("The screener runs after the market closes, so a stock is bought at the next "
               "trading day's opening price after it first appears, and sold at the next "
               "opening price after it drops off the list.",
               style={'textAlign': 'center', 'color': '#7f8c8d', 'fontSize': '13px',
                      'maxWidth': '720px', 'margin': '0 auto 25px'}),

        html.Div(id='sp-summary-cards'),

        html.H3("Open Positions", style={'textAlign': 'center', 'marginTop': '10px', 'color': '#2c3e50'}),
        html.Div(id='sp-open-table'),

        html.Hr(style={'margin': '40px 0'}),

        html.Div([
            html.H3("Closed Trades", style={'textAlign': 'center', 'color': '#2c3e50'}),
            html.Div([
                html.Label("Filter by ticker:", style={'marginRight': '10px'}),
                dcc.Dropdown(
                    id='sp-ticker-filter',
                    placeholder="All tickers",
                    style={'width': '200px', 'display': 'inline-block', 'verticalAlign': 'middle'},
                ),
            ], style={'textAlign': 'center', 'marginBottom': '15px'}),
        ]),
        html.Div(id='sp-closed-table'),

    ], style={'padding': '20px', 'maxWidth': '1200px', 'margin': '0 auto'})


layout = create_layout


@callback(
    Output('sp-summary-cards', 'children'),
    Output('sp-open-table', 'children'),
    Output('sp-closed-table', 'children'),
    Output('sp-ticker-filter', 'options'),
    Input('sp-ticker-filter', 'value'),
)
def update_page(ticker_filter):
    open_df = _get_open_positions(VERSION)
    closed_df = _get_closed_positions(VERSION)

    ticker_options = [{'label': t, 'value': t}
                      for t in sorted(closed_df['ticker'].unique())] if not closed_df.empty else []

    filtered_closed = closed_df
    if ticker_filter and not closed_df.empty:
        filtered_closed = closed_df[closed_df['ticker'] == ticker_filter]

    return (
        _summary_cards(open_df, filtered_closed),
        _format_open_table(open_df),
        _format_closed_table(filtered_closed),
        ticker_options,
    )
