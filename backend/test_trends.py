import traceback
from pytrends.request import TrendReq

pytrend = TrendReq(hl='en-US', tz=360)

try:
    print("\nFetching realtime trending searches...")
    df2 = pytrend.realtime_trending_searches(pn='US')
    print(df2['entityNames'].head())
except Exception as e:
    print(f"Failed realtime: {e}")

try:
    print("\nFetching daily trending searches global...")
    df3 = pytrend.trending_searches(pn='united_states')
    print(df3.head())
except Exception as e:
    print(f"Failed daily: {e}")

try:
    print("\nFetching related queries...")
    pytrend.build_payload(kw_list=['Concert', 'Festival'])
    print("Payload built")
except Exception as e:
    print(f"Failed payload: {e}")
