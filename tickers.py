import html
import re
import urllib.request
from functools import lru_cache

MAIN_MARKET_WATCH_URLS = (
    "https://www.saudiexchange.sa/wps/portal/saudiexchange/ourmarkets/main-market-watch?locale=en",
    "https://tadawulgroup.sa/wps/portal/saudiexchange/ourmarkets/main-market-watch?locale=en",
    "https://origin.tadawulgroup.sa/wps/portal/saudiexchange/ourmarkets/main-market-watch?locale=en",
)

STOCK_ANALYSIS_SAUDI_LIST_URL = "https://stockanalysis.com/list/saudi-stock-exchange/"

STATIC_MAIN_MARKET_TICKERS = [
    "2222.SR", "1120.SR", "1211.SR", "1180.SR", "7010.SR", "2010.SR", "2082.SR", "1010.SR",
    "4013.SR", "1150.SR", "1060.SR", "5110.SR", "2020.SR", "7020.SR", "1050.SR", "7203.SR",
    "1080.SR", "2280.SR", "4280.SR", "1140.SR", "4030.SR", "2380.SR", "7202.SR", "8210.SR",
    "4325.SR", "2382.SR", "8010.SR", "2223.SR", "1303.SR", "2290.SR", "4300.SR", "4250.SR",
    "4142.SR", "4190.SR", "6015.SR", "1111.SR", "1030.SR", "4100.SR", "1020.SR", "4002.SR",
    "4164.SR", "4263.SR", "4004.SR", "4200.SR", "2310.SR", "8313.SR", "4015.SR", "8230.SR",
    "1212.SR", "7030.SR", "4220.SR", "4090.SR", "2250.SR", "2083.SR", "4264.SR", "2350.SR",
    "4072.SR", "4017.SR", "4321.SR", "2381.SR", "2050.SR", "1322.SR", "4322.SR", "2330.SR",
    "2230.SR", "2270.SR", "2060.SR", "4210.SR", "1321.SR", "2080.SR", "4031.SR", "4003.SR",
    "4071.SR", "4161.SR", "4018.SR", "6004.SR", "1810.SR", "7200.SR", "4020.SR", "4001.SR",
    "4084.SR", "3020.SR", "4005.SR", "4291.SR", "3030.SR", "3040.SR", "8200.SR", "4019.SR",
    "6010.SR", "2081.SR", "2320.SR", "4150.SR", "4163.SR", "1830.SR", "4007.SR", "4310.SR",
    "4260.SR", "2070.SR", "4050.SR", "4165.SR", "4083.SR", "4162.SR", "7040.SR", "4009.SR",
    "2040.SR", "3050.SR", "2283.SR", "2190.SR", "1320.SR", "3092.SR", "6017.SR", "1831.SR",
    "1302.SR", "2084.SR", "4146.SR", "4192.SR", "7204.SR", "2240.SR", "4326.SR", "3010.SR",
    "3060.SR", "2284.SR", "4327.SR", "1834.SR", "2285.SR", "4292.SR", "4262.SR", "3080.SR",
    "2286.SR", "2300.SR", "6019.SR", "4016.SR", "1304.SR", "8030.SR", "2170.SR", "4261.SR",
    "4240.SR", "1833.SR", "4193.SR", "1183.SR", "1202.SR", "4323.SR", "4040.SR", "4012.SR",
    "8250.SR", "4143.SR", "2200.SR", "7211.SR", "6070.SR", "4320.SR", "4110.SR", "8060.SR",
    "3004.SR", "2281.SR", "4230.SR", "2150.SR", "2370.SR", "4081.SR", "1835.SR", "4080.SR",
    "6014.SR", "1324.SR", "6001.SR", "2140.SR", "1214.SR", "1182.SR", "2282.SR", "4290.SR",
    "1323.SR", "2110.SR", "6002.SR", "3002.SR", "2120.SR", "4014.SR", "8070.SR", "4170.SR",
    "4144.SR", "4008.SR", "4191.SR", "4145.SR", "2340.SR", "6018.SR", "4265.SR", "4147.SR",
    "3005.SR", "2287.SR", "2288.SR", "8240.SR", "8012.SR", "3090.SR", "4148.SR", "4180.SR",
    "1210.SR", "2160.SR", "4194.SR", "2030.SR", "4324.SR", "4011.SR", "1820.SR", "2001.SR",
    "4006.SR", "4082.SR", "3007.SR", "4051.SR", "3091.SR", "8040.SR", "8300.SR", "8120.SR",
    "2100.SR", "4270.SR", "1301.SR", "1832.SR", "2090.SR", "4130.SR", "4140.SR", "8020.SR",
    "8160.SR", "2210.SR", "6016.SR", "6090.SR", "2220.SR", "3008.SR", "4021.SR", "8280.SR",
    "1201.SR", "6020.SR", "6060.SR", "2130.SR", "7201.SR", "4061.SR", "8180.SR", "4070.SR",
    "2180.SR", "8170.SR", "8310.SR", "6050.SR", "6013.SR", "8100.SR", "2360.SR", "4141.SR",
    "1213.SR", "6040.SR", "8311.SR", "8050.SR", "4160.SR", "8150.SR", "6012.SR", "8190.SR",
    "8260.SR",
]

TASI_TICKERS_MAP = {
    "2222.SR": {"name": "أرامكو السعودية", "sector": "الطاقة"},
    "1120.SR": {"name": "مصرف الراجحي", "sector": "البنوك"},
    "1180.SR": {"name": "البنك الأهلي السعودي", "sector": "البنوك"},
    "7010.SR": {"name": "اس تي سي", "sector": "الاتصالات"},
    "2010.SR": {"name": "سابك", "sector": "المواد الأساسية"},
    "1211.SR": {"name": "معادن", "sector": "المواد الأساسية"},
    "1150.SR": {"name": "مصرف الإنماء", "sector": "البنوك"},
    "2082.SR": {"name": "أكوا باور", "sector": "المرافق العامة"},
    "4030.SR": {"name": "البحري", "sector": "النقل"},
    "2310.SR": {"name": "سبكيم العالمية", "sector": "المواد الأساسية"},
    "2020.SR": {"name": "سابك للمغذيات الزراعية", "sector": "المواد الأساسية"},
    "1010.SR": {"name": "بنك الرياض", "sector": "البنوك"},
    "1080.SR": {"name": "البنك العربي الوطني", "sector": "البنوك"},
    "1140.SR": {"name": "بنك البلاد", "sector": "البنوك"},
    "2280.SR": {"name": "المراعي", "sector": "إنتاج الأغذية"},
    "4003.SR": {"name": "إكسترا", "sector": "التجزئة"},
    "4190.SR": {"name": "جرير", "sector": "التجزئة"},
    "7020.SR": {"name": "موبايلي", "sector": "الاتصالات"},
    "2350.SR": {"name": "كيان السعودية", "sector": "المواد الأساسية"},
    "4220.SR": {"name": "سيرا", "sector": "السفر والسياحة"},
    "4090.SR": {"name": "طيبة للاستثمار", "sector": "العقارات"},
    "2120.SR": {"name": "متطورة", "sector": "الاستثمار والتمويل"},
    "4250.SR": {"name": "جبل عمر", "sector": "العقارات"},
    "4150.SR": {"name": "العقارية", "sector": "العقارات"},
    "1810.SR": {"name": "مجموعة سيرا", "sector": "السفر والسياحة"},
    "1301.SR": {"name": "أملاك", "sector": "الاستثمار والتمويل"},
    "4002.SR": {"name": "المواساة", "sector": "الرعاية الصحية"},
    "4005.SR": {"name": "دله الصحية", "sector": "الرعاية الصحية"},
    "4001.SR": {"name": "أسواق العثيم", "sector": "تجزئة الأغذية"},
    "2050.SR": {"name": "صافولا", "sector": "إنتاج الأغذية"},
    "2080.SR": {"name": "الغاز", "sector": "المرافق العامة"},
    "2090.SR": {"name": "الجبس", "sector": "المواد الأساسية"},
    "2100.SR": {"name": "وفرة", "sector": "إنتاج الأغذية"},
    "2110.SR": {"name": "اللجين", "sector": "المواد الأساسية"},
    "2140.SR": {"name": "أييان", "sector": "الرعاية الصحية"},
    "2150.SR": {"name": "زجاج", "sector": "المواد الأساسية"},
    "2160.SR": {"name": "أميانتيت", "sector": "السلع الرأسمالية"},
    "2170.SR": {"name": "اللجين", "sector": "المواد الأساسية"}
}

TASI_TICKERS = STATIC_MAIN_MARKET_TICKERS


def _is_fund_or_reit(name: str) -> bool:
    upper_name = name.upper()
    excluded_terms = (
        "REIT",
        "ETF",
        "FUND",
        "INCOME",
        "SUKUK",
        "صندوق",
        "ريت",
    )
    return any(term in upper_name for term in excluded_terms)


def _is_nomu_symbol(symbol: str) -> bool:
    return symbol.startswith(("95", "96"))


def _fetch_page(url: str) -> str:
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (compatible; TasiSwingTrader/1.0)",
            "Accept-Language": "en",
        },
    )

    with urllib.request.urlopen(request, timeout=20) as response:
        return response.read().decode("utf-8", errors="ignore")


def _extract_stockanalysis_tickers(page: str) -> list[str]:
    matches = re.findall(
        r"\d+\s*<a[^>]*>(\d{4})</a>\s*([^<]+?)\s+(?:\d|--)",
        page,
        flags=re.IGNORECASE | re.DOTALL,
    )

    tickers = []
    seen = set()
    for symbol, raw_name in matches:
        name = html.unescape(re.sub(r"\s+", " ", raw_name)).strip()
        if _is_nomu_symbol(symbol) or _is_fund_or_reit(name):
            continue

        ticker = f"{symbol}.SR"
        if ticker in seen:
            continue

        TASI_TICKERS_MAP.setdefault(ticker, {"name": name, "sector": "غير محدد"})
        tickers.append(ticker)
        seen.add(ticker)

    return tickers


@lru_cache(maxsize=1)
def enrich_ticker_names_from_investpy() -> None:
    """Fill missing stock names from investpy's bundled Saudi stock metadata."""
    try:
        import investpy

        stocks = investpy.get_stocks(country="saudi arabia")
    except Exception as exc:
        print(f"Could not enrich stock names from investpy: {exc}")
        return

    for _, row in stocks.iterrows():
        symbol = str(row.get("symbol", "")).strip()
        if not re.fullmatch(r"\d{4}", symbol) or _is_nomu_symbol(symbol):
            continue

        short_name = str(row.get("name", "")).strip()
        full_name = str(row.get("full_name", "")).strip()
        name = full_name or short_name
        if not name or _is_fund_or_reit(name):
            continue

        ticker = f"{symbol}.SR"
        if TASI_TICKERS_MAP.get(ticker, {}).get("name") and TASI_TICKERS_MAP[ticker]["name"] != ticker:
            continue

        TASI_TICKERS_MAP[ticker] = {
            "name": name,
            "sector": TASI_TICKERS_MAP.get(ticker, {}).get("sector", "غير محدد"),
        }


def get_stock_display_name(ticker: str) -> str:
    enrich_ticker_names_from_investpy()
    ticker_info = TASI_TICKERS_MAP.get(ticker, {})
    name = ticker_info.get("name")
    if name and name != ticker:
        return name

    try:
        import yfinance as yf

        info = yf.Ticker(ticker).get_info()
        name = info.get("longName") or info.get("shortName")
        if name:
            TASI_TICKERS_MAP[ticker] = {
                "name": name,
                "sector": ticker_info.get("sector", "غير محدد"),
            }
            return name
    except Exception as exc:
        print(f"Could not fetch company name for {ticker}: {exc}")

    return "اسم الشركة غير متوفر"


@lru_cache(maxsize=1)
def fetch_main_market_tickers() -> list[str]:
    """Fetch current Saudi main-market stock tickers and exclude Nomu/funds when identifiable."""
    last_error = None
    page = ""
    for url in MAIN_MARKET_WATCH_URLS:
        try:
            page = _fetch_page(url)
            break
        except Exception as exc:
            last_error = exc

    if not page:
        try:
            page = _fetch_page(STOCK_ANALYSIS_SAUDI_LIST_URL)
            tickers = _extract_stockanalysis_tickers(page)
            if tickers:
                return tickers
        except Exception as exc:
            last_error = exc

        raise RuntimeError(f"Could not fetch Saudi market ticker pages: {last_error}")

    matches = re.findall(
        r"companySymbol=(\d{4})[^>]*>\s*([^<]+?)\s*<",
        page,
        flags=re.IGNORECASE | re.DOTALL,
    )

    tickers = []
    seen = set()
    for symbol, raw_name in matches:
        name = html.unescape(re.sub(r"\s+", " ", raw_name)).strip()
        if not name or _is_nomu_symbol(symbol) or _is_fund_or_reit(name):
            continue

        ticker = f"{symbol}.SR"
        if ticker in seen:
            continue

        TASI_TICKERS_MAP.setdefault(ticker, {"name": name, "sector": "غير محدد"})
        tickers.append(ticker)
        seen.add(ticker)

    if not tickers:
        symbols = re.findall(r"companySymbol=(\d{4})", page, flags=re.IGNORECASE)
        for symbol in symbols:
            if _is_nomu_symbol(symbol):
                continue
            ticker = f"{symbol}.SR"
            if ticker not in seen:
                tickers.append(ticker)
                seen.add(ticker)

    if not tickers:
        raise RuntimeError("Could not extract main market tickers from Saudi Exchange.")

    return tickers


def get_main_market_tickers() -> list[str]:
    """Return dynamic main-market tickers, falling back to the bundled list if the source is unavailable."""
    enrich_ticker_names_from_investpy()
    try:
        return fetch_main_market_tickers()
    except Exception as exc:
        print(f"Using fallback ticker list because Saudi Exchange fetch failed: {exc}")
        return TASI_TICKERS
